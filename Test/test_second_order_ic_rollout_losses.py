"""Check the shared IC rollout loss and its epoch-loop integration."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy
import pytest
import torch

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.append(SRC)

from HLaSDI.LatentDynamics import SOME, SOME_weak
from HLaSDI.LatentDynamics.LatentDynamics import LD_Loss_Container
from HLaSDI.Schemas import SOMELatentDynamicsConfig, WeakSOMELatentDynamicsConfig
from HLaSDI.Trainer.Second_Order_Rollout import Second_Order_Rollout
from HLaSDI.Trainer.Second_Order_Weak import Second_Order_Weak


class _Physics:
    """Return physics ICs that differ from the first training frame."""

    def initial_condition(self, params: numpy.ndarray) -> list[numpy.ndarray]:
        """Return two displacement and velocity coordinates."""
        parameter: float = float(params[0])
        return [numpy.array([[2.0 + parameter], [4.0 - parameter]], dtype=numpy.float32),
                numpy.array([[0.5 - parameter], [1.5 + parameter]], dtype=numpy.float32)]


class _Autoencoder(torch.nn.Module):
    """Apply separate trainable maps to displacement and velocity frames."""

    def __init__(self, device: str) -> None:
        """Set fixed weights and record encoder and decoder input sizes."""
        super().__init__()
        self.trainable: bool = True
        self.encoder_D = torch.nn.Parameter(torch.tensor([[0.3, -0.2], [0.1, 0.4]], device=device))
        self.encoder_V = torch.nn.Parameter(torch.tensor([[0.2, 0.1], [-0.3, 0.5]], device=device))
        self.decoder_D = torch.nn.Parameter(torch.tensor([[0.4, 0.2], [0.1, -0.1]], device=device))
        self.decoder_V = torch.nn.Parameter(torch.tensor([[0.5, -0.2], [0.2, 0.3]], device=device))
        self.encode_inputs: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.decode_sizes: list[int] = []

    def Encode(self, D: torch.Tensor, V: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map frames of shape [N, 2, 1] to latent states of shape [N, 2]."""
        self.encode_inputs.append((D, V))
        return D.flatten(1) @ self.encoder_D, V.flatten(1) @ self.encoder_V

    def Decode(self, D: torch.Tensor, V: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map latent states to frames without changing the frame count."""
        self.decode_sizes.append(D.shape[0])
        return (D @ self.decoder_D).unsqueeze(-1), (V @ self.decoder_V).unsqueeze(-1)


class _Dynamics(torch.nn.Module):
    """Produce trainable trajectories and record each simulation call."""

    def __init__(self, device: str) -> None:
        """Set a fixed dynamics scale for loss and gradient comparisons."""
        super().__init__()
        self.trainable: bool = True
        self.scale = torch.nn.Parameter(torch.tensor(0.7, device=device))
        self.calls: list[dict[str, object]] = []

    def simulate(
            self, IC: list[list[torch.Tensor]], t_Grid: list[torch.Tensor],
            params: numpy.ndarray, time_domain: list[numpy.ndarray | torch.Tensor]) -> list[list[torch.Tensor]]:
        """Use absolute time and the full reference domain in the prediction."""
        self.calls.append(dict(IC=IC, t_Grid=t_Grid, params=params, time_domain=time_domain))
        predictions: list[list[torch.Tensor]] = []
        for states, grid, domain, parameter in zip(IC, t_Grid, time_domain, params):
            state_grid: torch.Tensor = grid.to(dtype=states[0].dtype)
            reference_grid: torch.Tensor = torch.as_tensor(
                domain, dtype=states[0].dtype, device=states[0].device)
            elapsed: torch.Tensor = (state_grid - state_grid[0])[:, None]
            tau: torch.Tensor = (state_grid - reference_grid[0])[:, None] / (reference_grid[-1] - reference_grid[0])
            predictions.append([
                states[0][None, :] + self.scale * elapsed + tau * float(parameter[0]),
                states[1][None, :] - self.scale * elapsed.square() + 0.2 * tau,
            ])
        return predictions

    def move_parameters_to_device(self, device: str) -> None:
        """Match the latent-dynamics device interface used by Iterate."""
        self.to(device)

    def compute_losses(
            self, Latent_States: list[list[torch.Tensor]], t_Grid: list[torch.Tensor],
            step_in_round: int, params: numpy.ndarray) -> LD_Loss_Container:
        """Accept the round-local count and keep a differentiable objective."""
        return LD_Loss_Container(
            losses={"LD": self.scale.square()}, weights={"LD": 0.01}, params=params)


def _trainer(
        trainer_type: type[Second_Order_Rollout], loss_type: str,
        normalize: bool, device: str) -> Second_Order_Rollout:
    """Construct only the trainer state required by the IC loss helper."""
    trainer: Second_Order_Rollout = trainer_type.__new__(trainer_type)
    trainer.physics = _Physics()
    trainer.encoder_decoder = _Autoencoder(device)
    trainer.latent_dynamics = _Dynamics(device)
    trainer.param_space = SimpleNamespace(
        train_space=numpy.array([[0.2], [0.7]], dtype=numpy.float32), n_train=lambda: 2)
    trainer.loss_types = {"IC_rollout": loss_type}
    trainer.normalization_enabled = normalize
    trainer.data_mean = [torch.tensor(1.2), torch.tensor(0.0)]
    trainer.data_std = [torch.tensor(2.0), torch.tensor(2.0)]
    trainer.config = SimpleNamespace(profiler_epoch=None)
    trainer._metrics_cache = []
    return trainer


def _training_data(
        trainer: Second_Order_Rollout, device: str) -> tuple[list[list[torch.Tensor]], list[torch.Tensor]]:
    """Make normalized targets on unequal, nonuniform, nonzero-start time grids."""
    grids: list[torch.Tensor] = [
        torch.tensor([2.0, 2.1, 2.4, 3.0], device=device),
        torch.tensor([5.0, 5.6, 6.0], device=device),
    ]
    targets: list[list[torch.Tensor]] = []
    for i, grid in enumerate(grids):
        D: torch.Tensor = torch.arange(grid.numel() * 2, device=device, dtype=torch.float32).reshape(-1, 2, 1) * 0.3 + i
        V: torch.Tensor = 0.2 * D - 0.4
        targets.append([trainer.normalize(D, 0).detach().requires_grad_(),
                        trainer.normalize(V, 1).detach().requires_grad_()])
    return targets, grids


def _reference_losses(
        trainer: Second_Order_Rollout, targets: list[list[torch.Tensor]],
        grids: list[torch.Tensor], proportion: float, device: str) -> list[torch.Tensor]:
    """Use the original tensor cutoff loop and per-parameter loss reduction."""
    losses: list[torch.Tensor] = [torch.zeros(1, device=device) for _ in range(4)]
    for i, grid in enumerate(grids):
        cutoff: float = proportion * (grid[-1].item() - grid[0].item()) + grid[0].item()
        length: int = 0
        for time in grid:
            if time > cutoff:
                break
            length += 1
        parameter: numpy.ndarray = trainer.param_space.train_space[i]
        raw_IC: list[numpy.ndarray] = trainer.physics.initial_condition(parameter)
        D_IC: torch.Tensor = trainer.normalize(torch.tensor(raw_IC[0], device=device).unsqueeze(0), 0)
        V_IC: torch.Tensor = trainer.normalize(torch.tensor(raw_IC[1], device=device).unsqueeze(0), 1)
        Z_D_IC, Z_V_IC = trainer.encoder_decoder.Encode(D_IC, V_IC)
        prediction: list[list[torch.Tensor]] = trainer.latent_dynamics.simulate(
            IC=[[Z_D_IC.reshape(-1), Z_V_IC.reshape(-1)]], t_Grid=[grid[:length].clone()],
            params=parameter.reshape(1, -1), time_domain=[grid.detach().cpu().numpy()])
        Z_D_pred, Z_V_pred = prediction[0]
        D_pred, V_pred = trainer.encoder_decoder.Decode(Z_D_pred, Z_V_pred)
        D_target, V_target = [target[:length] for target in targets[i]]
        Z_D_target, Z_V_target = trainer.encoder_decoder.Encode(D_target, V_target)
        differences: tuple[torch.Tensor, ...] = (
            Z_D_target - Z_D_pred, Z_V_target - Z_V_pred, D_target - D_pred, V_target - V_pred)
        for j, difference in enumerate(differences):
            errors: torch.Tensor = difference.square() if trainer.loss_types['IC_rollout'] == "MSE" else difference.abs()
            losses[j] = losses[j] + errors.mean()
    return losses


def _some_model(weak: bool) -> SOME:
    """Build small SOME experts with distinct coefficients and a time-dependent gate."""
    data: dict[str, object] = {
        "type": "some_w" if weak else "some", "trainable": True,
        "rk4_affine_block_size": 8,
        "loss_weights": {"LD": 1.0, "coef": 1.0, "diversity/D": 1.0,
                         "diversity/V": 1.0, "tail/D": 1.0, "tail/V": 1.0},
        "some": {
            "n_experts_D": 2, "n_experts_V": 2, "n_active_D": 1, "n_active_V": 1,
            "hidden_widths": [2], "activations": ["tanh"], "use_biases": True,
            "coef_norm": "l2", "use_mask": True, "mask_threshold": 1.0e-3,
            "first_mask_step": 100, "mask_update_freq": 100,
        },
    }
    config: SOMELatentDynamicsConfig | WeakSOMELatentDynamicsConfig
    if weak:
        data["weak"] = {"test_func_type": "PC-poly", "test_func_width": 0.5, "overlap": 0.5}
        config = WeakSOMELatentDynamicsConfig.model_validate(data)
    else:
        config = SOMELatentDynamicsConfig.model_validate(data)
    model_type: type[SOME] = SOME_weak if weak else SOME
    model: SOME = model_type(n_z=2, Uniform_t_Grid=False, n_p=1, config=config)
    with torch.no_grad():
        model.unmasked_K.copy_(torch.tensor([
            [[-0.3, 0.08], [0.05, -0.25]], [[-0.2, -0.04], [0.03, -0.4]]]))
        model.unmasked_C.copy_(torch.tensor([
            [[-0.1, 0.02], [0.0, -0.15]], [[-0.2, 0.0], [-0.01, -0.08]]]))
        model.unmasked_b.copy_(torch.tensor([[[0.03, -0.02]], [[-0.04, 0.05]]]))
        for parameter in model.w.parameters():
            parameter.uniform_(-0.2, 0.2)
    return model


@pytest.mark.parametrize("trainer_type", [Second_Order_Rollout, Second_Order_Weak])
@pytest.mark.parametrize("loss_type", ["MSE", "MAE"])
@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_IC_rollout_losses_and_gradients_match_original_loop(
        trainer_type: type[Second_Order_Rollout], loss_type: str,
        normalize: bool, device: str) -> None:
    """Preserve IC normalization, full-domain times, target gradients, and loss weighting."""
    trainer: Second_Order_Rollout = _trainer(trainer_type, loss_type, normalize, device)
    reference: Second_Order_Rollout = _trainer(trainer_type, loss_type, normalize, device)
    targets, grids = _training_data(trainer, device)
    reference_targets: list[list[torch.Tensor]] = [
        [target.detach().clone().requires_grad_() for target in pair] for pair in targets]

    actual: tuple[torch.Tensor, ...] = trainer._IC_rollout_losses(
        targets, grids, [grid.detach().cpu().numpy() for grid in grids],
        trainer.encoder_decoder, 0.4, device)
    expected: list[torch.Tensor] = _reference_losses(reference, reference_targets, grids, 0.4, device)

    calls: list[dict[str, object]] = trainer.latent_dynamics.calls
    assert len(calls) == 1
    call: dict[str, object] = calls[0]
    assert len(call["IC"]) == 2
    assert [len(grid) for grid in call["t_Grid"]] == [3, 1]
    assert trainer.encoder_decoder.decode_sizes == [4]
    assert [D.shape[0] for D, _ in trainer.encoder_decoder.encode_inputs] == [2, 4]
    numpy.testing.assert_array_equal(call["params"], trainer.param_space.train_space)
    for i, grid in enumerate(grids):
        domain = call["time_domain"][i]
        domain_values: numpy.ndarray = domain.cpu().numpy() if isinstance(domain, torch.Tensor) else domain
        numpy.testing.assert_array_equal(domain_values, grid.cpu().numpy())
        assert call["t_Grid"][i].data_ptr() == grid.data_ptr()
        if device == "cuda":
            assert domain is grid
        raw_IC: list[numpy.ndarray] = trainer.physics.initial_condition(trainer.param_space.train_space[i])
        for component in range(2):
            IC_target: torch.Tensor = trainer.normalize(torch.tensor(raw_IC[component], device=device).unsqueeze(0), component)
            torch.testing.assert_close(trainer.encoder_decoder.encode_inputs[0][component][i:i + 1], IC_target)
    # The target encoder sees valid frames only, in exactly the prediction order.
    for component in range(2):
        packed_targets: torch.Tensor = torch.cat((targets[0][component][:3], targets[1][component][:1]))
        torch.testing.assert_close(trainer.encoder_decoder.encode_inputs[1][component], packed_targets)
    metrics: dict[str, float | int | torch.Tensor] = dict(trainer._metrics_cache)
    assert metrics["IC_rollout/batch_size"] == 2
    assert metrics["IC_rollout/padding_efficiency"] == pytest.approx(4 / 6)

    for result, baseline in zip(actual, expected):
        assert result.shape == (1,)
        torch.testing.assert_close(result, baseline, rtol=1.0e-6, atol=1.0e-7)
    inputs: list[torch.Tensor] = [*trainer.encoder_decoder.parameters(), *trainer.latent_dynamics.parameters(),
                                 *(target for pair in targets for target in pair)]
    reference_inputs: list[torch.Tensor] = [*reference.encoder_decoder.parameters(), *reference.latent_dynamics.parameters(),
                                           *(target for pair in reference_targets for target in pair)]
    gradients: tuple[torch.Tensor, ...] = torch.autograd.grad(sum(actual), inputs)
    reference_gradients: tuple[torch.Tensor, ...] = torch.autograd.grad(sum(expected), reference_inputs)
    for gradient, baseline in zip(gradients, reference_gradients):
        assert torch.isfinite(gradient).all()
        torch.testing.assert_close(gradient, baseline, rtol=1.0e-6, atol=1.0e-7)


@pytest.mark.parametrize("trainer_type", [Second_Order_Rollout, Second_Order_Weak])
@pytest.mark.parametrize("loss_type", ["MSE", "MAE"])
@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_IC_rollout_some_matches_scalar_reference_and_dispatches_cuda_once(
        trainer_type: type[Second_Order_Rollout], loss_type: str, device: str,
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Check real SOME loss gradients and the CUDA batch with a one-frame trajectory."""
    torch.manual_seed(17)
    trainer: Second_Order_Rollout = _trainer(trainer_type, loss_type, True, device)
    reference: Second_Order_Rollout = _trainer(trainer_type, loss_type, True, "cpu")
    model: SOME = _some_model(trainer_type is Second_Order_Weak)
    scalar: SOME = _some_model(trainer_type is Second_Order_Weak)
    scalar.load(model.export())
    model.move_parameters_to_device(device)
    trainer.latent_dynamics = model
    reference.latent_dynamics = scalar
    stage_calls: list[int] = []
    original_stages = model._precompute_affine_stage_coefficients

    def counted_stages(*args: object, **kwargs: object) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Record each batched coefficient preparation before calling the real method."""
        stage_calls.append(1)
        return original_stages(*args, **kwargs)

    monkeypatch.setattr(model, "_precompute_affine_stage_coefficients", counted_stages)
    targets, grids = _training_data(trainer, device)
    reference_targets: list[list[torch.Tensor]] = [
        [target.detach().cpu().clone().requires_grad_() for target in pair] for pair in targets]
    actual: tuple[torch.Tensor, ...] = trainer._IC_rollout_losses(
        targets, grids, [grid.cpu().numpy() for grid in grids], trainer.encoder_decoder, 0.4, device)
    expected: list[torch.Tensor] = _reference_losses(
        reference, reference_targets, [grid.cpu() for grid in grids], 0.4, "cpu")

    assert len(stage_calls) == (1 if device == "cuda" else 0)
    assert trainer.encoder_decoder.decode_sizes == [4]
    for result, baseline in zip(actual, expected):
        torch.testing.assert_close(result.cpu(), baseline, rtol=3.0e-5, atol=3.0e-6)
    inputs: list[torch.Tensor] = [*trainer.encoder_decoder.parameters(), *model.parameters(),
                                 *(target for pair in targets for target in pair)]
    reference_inputs: list[torch.Tensor] = [*reference.encoder_decoder.parameters(), *scalar.parameters(),
                                           *(target for pair in reference_targets for target in pair)]
    gradients: tuple[torch.Tensor, ...] = torch.autograd.grad(sum(actual), inputs)
    reference_gradients: tuple[torch.Tensor, ...] = torch.autograd.grad(sum(expected), reference_inputs)
    for gradient, baseline in zip(gradients, reference_gradients):
        assert torch.isfinite(gradient).all()
        torch.testing.assert_close(gradient.cpu(), baseline, rtol=5.0e-4, atol=5.0e-6)


@pytest.mark.parametrize("trainer_type", [Second_Order_Rollout, Second_Order_Weak])
def test_IC_rollout_empty_batch_skips_encoding_and_simulation(
        trainer_type: type[Second_Order_Rollout]) -> None:
    """An empty training batch contributes zero without encoding or solving."""
    trainer: Second_Order_Rollout = _trainer(trainer_type, "MSE", False, "cpu")
    losses: tuple[torch.Tensor, ...] = trainer._IC_rollout_losses(
        [], [], [], trainer.encoder_decoder, 0.4, "cpu")
    assert trainer.latent_dynamics.calls == []
    assert trainer.encoder_decoder.encode_inputs == []
    assert trainer.encoder_decoder.decode_sizes == []
    for loss in losses:
        torch.testing.assert_close(loss, torch.zeros(1), rtol=0.0, atol=0.0)


@pytest.mark.parametrize("trainer_type", [Second_Order_Rollout, Second_Order_Weak])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("proportion", [0.0, 0.1, 0.4, 0.6, 1.0])
def test_IC_rollout_selects_current_prefix_without_cached_setup(
        trainer_type: type[Second_Order_Rollout], dtype: torch.dtype, proportion: float) -> None:
    """Match tensor cutoff rounding, equal endpoints, and one-frame horizons."""
    trainer: Second_Order_Rollout = _trainer(trainer_type, "MSE", False, "cpu")
    targets, grids = _training_data(trainer, "cpu")
    grids = [grid.to(dtype) for grid in grids]
    trainer._IC_rollout_losses(targets, grids, [grid.numpy() for grid in grids],
                              trainer.encoder_decoder, proportion, "cpu")
    reference: Second_Order_Rollout = _trainer(trainer_type, "MSE", False, "cpu")
    _reference_losses(reference, targets, grids, proportion, "cpu")
    assert len(trainer.latent_dynamics.calls) == 1
    for grid, expected in zip(trainer.latent_dynamics.calls[0]["t_Grid"], reference.latent_dynamics.calls):
        torch.testing.assert_close(grid, expected["t_Grid"][0])


def _skip_weak_data_setup(self: Second_Order_Weak) -> None:
    """Skip weak test functions when weak residual losses are disabled."""


def _skip_checkpoint(self: Second_Order_Rollout, encoder_decoder: _Autoencoder, iter: int) -> None:
    """Avoid checkpoint files in the short epoch-loop test."""


@pytest.mark.parametrize("trainer_type", [Second_Order_Rollout, Second_Order_Weak])
@pytest.mark.parametrize("initial_proportion, weight", [(0.4, 1.0), (-0.4, 1.0), (0.4, 0.0)])
@pytest.mark.parametrize("extended_round", [False, True])
def test_Iterate_calls_shared_IC_losses_only_when_active(
        trainer_type: type[Second_Order_Rollout], initial_proportion: float, weight: float,
        extended_round: bool,
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run both epoch loops, including extended rounds, through activation and curriculum changes."""
    trainer: Second_Order_Rollout = _trainer(trainer_type, "MSE", False, "cpu")
    targets, grids = _training_data(trainer, "cpu")
    trainer.U_Train = [[target.detach() for target in pair] for pair in targets]
    trainer.t_Train = grids
    trainer.n_IC = 2
    trainer.device = "cpu"
    trainer.lr = 0.001
    trainer.gradient_clip = 100.0
    trainer.warmup_epochs = 0
    trainer.noise_ratio = 0.0
    trainer.max_iter = 6
    trainer.p_rollout_init = 0.0
    trainer.max_p_rollout = 1.0
    trainer.dp_per_update = 0.2
    trainer.rollout_update_freq = 2
    trainer.p_IC_rollout_init = initial_proportion
    trainer.max_p_IC_rollout = 0.8
    trainer.IC_dp_per_update = 0.4
    trainer.IC_rollout_update_freq = 1
    trainer.loss_weights = {"recon": 0.0, "consistency": 0.0, "chain_rule": 0.0,
                            "rollout": 0.0, "IC_rollout": weight}
    trainer._metrics_cache = []
    trainer.metrics_path = str(tmp_path / "metrics.jsonl")
    monkeypatch.setattr(Second_Order_Weak, "_prepare_weak_form_data", _skip_weak_data_setup)
    monkeypatch.setattr(Second_Order_Rollout, "_Save_Checkpoint", _skip_checkpoint)

    # Use a nonzero global start to check that the curriculum resets within each round.
    if extended_round:
        trainer.restart_iter = 1
        trainer.n_iter = 2
        trainer.max_greedy_iter = 2
        trainer.config = SimpleNamespace(profiler_epoch=None)
        trainer.Load_Checkpoint = Mock(return_value=(trainer.encoder_decoder, 1))
        trainer.train()
        assert trainer.restart_iter == 6
        trainer.Load_Checkpoint.assert_called_once_with()
    else:
        trainer.Iterate(start_iter=1, end_iter=6)
    expected_lengths: list[int] = []
    for epoch in range(5):
        proportion: float = min(0.8, initial_proportion + 0.4 * epoch)
        if weight <= 0.0 or proportion <= 0.0:
            continue
        for grid in grids:
            cutoff: float = proportion * (grid[-1].item() - grid[0].item()) + grid[0].item()
            expected_lengths.append(sum(not bool(time > cutoff) for time in grid))
    assert [len(grid) for call in trainer.latent_dynamics.calls for grid in call["t_Grid"]] == expected_lengths
    assert len(trainer.latent_dynamics.calls) == len(expected_lengths) // 2
