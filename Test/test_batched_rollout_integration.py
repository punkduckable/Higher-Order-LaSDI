"""Invariants of the shared second-order sampled-rollout loss path."""

import contextlib
import os
import sys
from types import SimpleNamespace
from typing import ContextManager

import numpy
import pytest
import torch

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.append(SRC)

from HLaSDI.Trainer.Second_Order_Rollout import Second_Order_Rollout
from HLaSDI.Trainer.Second_Order_Weak import Second_Order_Weak


class _Dynamics:
    """Record calls while producing differentiable, time-dependent trajectories."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def simulate(
            self,
            IC: list[list[torch.Tensor]],
            t_Grid: list[numpy.ndarray | torch.Tensor],
            params: numpy.ndarray,
            time_domain: list[numpy.ndarray | torch.Tensor]) -> list[list[torch.Tensor]]:
        """Return one displacement/velocity pair per supplied window."""
        self.calls.append(dict(IC=IC, t_Grid=t_Grid, params=params, time_domain=time_domain))
        predictions: list[list[torch.Tensor]] = []
        for states, grid, parameter in zip(IC, t_Grid, params):
            t = torch.as_tensor(grid, dtype=states[0].dtype, device=states[0].device)
            elapsed = (t - t[0])[:, None]
            predictions.append([
                states[0][None, :] + 0.5 * elapsed + float(parameter[0]) * 0.1,
                states[1][None, :] + elapsed.square() - float(parameter[0]) * 0.2,
            ])
        return predictions


class _Decoder:
    """Decode latent vectors into frames with one extra spatial axis."""

    def __init__(self) -> None:
        """Record how many valid frames each decoder call receives."""
        self.frame_counts: list[int] = []

    def Decode(
            self, displacement: torch.Tensor,
            velocity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply two distinct affine maps to the valid predicted frames."""
        self.frame_counts.append(displacement.shape[0])
        return (2.0 * displacement + 0.3).unsqueeze(-1), (-3.0 * velocity).unsqueeze(-1)


class _TrainerHarness:
    """Provide only the fields needed by the shared rollout helper."""

    def __init__(self, loss_type: str) -> None:
        self.latent_dynamics = _Dynamics()
        self.param_space = SimpleNamespace(
            train_space=numpy.array([[0.2], [0.7]], dtype=numpy.float32))
        self.n_rollouts = 2
        self.loss_types = {"rollout": loss_type}
        self.metrics: dict[str, float] = {}

    def _profile_region(self, name: str) -> ContextManager[None]:
        """Disable profiling for this focused CPU unit test."""
        return contextlib.nullcontext()

    def _cache_metric(self, key: str, value: float | int) -> None:
        """Retain packing metrics for explicit assertions."""
        self.metrics[key] = float(value)


@pytest.mark.parametrize("trainer_type", [Second_Order_Rollout, Second_Order_Weak])
@pytest.mark.parametrize("loss_type", ["MSE", "MAE"])
@pytest.mark.parametrize("empty_parameter_position", [None, 0, 1, 2])
@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_rollout_loss_batches_once_and_preserves_window_parameter_weighting(
        trainer_type: type[Second_Order_Rollout], loss_type: str,
        empty_parameter_position: int | None, device: str,
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Unequal window lengths/counts must not turn into a global frame mean."""
    def fixed_choice(rollable: numpy.ndarray, size: int, replace: bool) -> numpy.ndarray:
        """Choose the first and last available starts without random-state dependence."""
        assert not replace
        return numpy.array([rollable[0]] if size == 1 else [rollable[0], rollable[-1]])

    monkeypatch.setattr(numpy.random, "choice", fixed_choice)
    harness = _TrainerHarness(loss_type)
    grids = [torch.tensor([0.0, 0.1, 0.4, 1.0], device=device),
             torch.tensor([0.0, 0.7, 1.0], device=device)]
    latent_states = [
        [torch.tensor([[0.1, 0.2], [0.4, 0.3], [0.2, 0.6], [0.8, 0.1]], device=device, requires_grad=True),
         torch.tensor([[0.3, 0.5], [0.6, 0.1], [0.2, 0.4], [0.7, 0.9]], device=device, requires_grad=True)],
        [torch.tensor([[0.9, 0.2], [0.1, 0.5], [0.4, 0.7]], device=device, requires_grad=True),
         torch.tensor([[0.4, 0.3], [0.6, 0.2], [0.8, 0.1]], device=device, requires_grad=True)],
    ]
    if empty_parameter_position is not None:
        # Insert a parameter with no rollable windows before, between, or after valid ones.
        # This checks that zero counts do not shift the consecutive window slices.
        grids.insert(empty_parameter_position, torch.tensor([0.0], device=device))
        latent_states.insert(empty_parameter_position, [
            torch.tensor([[0.5, 0.8]], device=device, requires_grad=True),
            torch.tensor([[0.6, 0.2]], device=device, requires_grad=True),
        ])
        harness.param_space.train_space = numpy.insert(
            harness.param_space.train_space, empty_parameter_position, [0.9], axis=0)
    FOM_targets = [
        [(1.2 * states[0].detach()).unsqueeze(-1),
         (0.8 * states[1].detach()).unsqueeze(-1)] for states in latent_states
    ]
    decoder = _Decoder()
    actual = trainer_type._rollout_losses(
        harness, latent_states, FOM_targets, grids,
        [grid.cpu().numpy() for grid in grids], decoder, 0.4, device)

    assert len(harness.latent_dynamics.calls) == 1
    assert decoder.frame_counts == [7]
    call = harness.latent_dynamics.calls[0]
    assert [len(grid) for grid in call["t_Grid"]] == [3, 2, 2]
    assert harness.metrics["rollout/batch_size"] == 3
    assert harness.metrics["rollout/padding_efficiency"] == pytest.approx(7 / 9)

    # Independent nested-loop reduction: mean over each whole window, mean
    # those windows within a parameter, then sum parameters with nonempty groups.
    expected_per_parameter: list[list[list[torch.Tensor]]] = [[] for _ in latent_states]
    predictions = harness.latent_dynamics.simulate(**call)
    for grid, parameter, prediction in zip(call["t_Grid"], call["params"], predictions):
        parameter_index = int(numpy.flatnonzero(numpy.all(
            harness.param_space.train_space == parameter, axis=1))[0])
        grid_values = numpy.asarray(grid) if isinstance(grid, numpy.ndarray) else grid.cpu().numpy()
        start = int(numpy.where(grids[parameter_index].cpu().numpy() == grid_values[0])[0][0])
        end = start + len(grid)
        Z_D, Z_V = prediction
        D, V = _Decoder().Decode(Z_D, Z_V)
        targets = (
            latent_states[parameter_index][0][start:end],
            latent_states[parameter_index][1][start:end],
            FOM_targets[parameter_index][0][start:end],
            FOM_targets[parameter_index][1][start:end],
        )
        differences = (targets[0] - Z_D, targets[1] - Z_V, D - targets[2], V - targets[3])
        if loss_type == "MSE":
            window_losses = [difference.square().mean() for difference in differences]
        else:
            window_losses = [difference.abs().mean() for difference in differences]
        expected_per_parameter[parameter_index].append(window_losses)
    expected = [
        sum(sum(windows[j] for windows in group) / len(group)
            for group in expected_per_parameter if group) for j in range(4)
    ]
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result, reference, rtol=1.0e-6, atol=1.0e-7)
    states: list[torch.Tensor] = [state for pair in latent_states for state in pair]
    reference_gradients: tuple[torch.Tensor | None, ...] = torch.autograd.grad(
        sum(expected), states, retain_graph=True, allow_unused=True)
    sum(actual).backward()
    for state, reference_gradient in zip(states, reference_gradients):
        if reference_gradient is None:
            assert state.grad is None
        else:
            assert state.grad is not None and torch.isfinite(state.grad).all()
            torch.testing.assert_close(state.grad, reference_gradient, rtol=1.0e-6, atol=1.0e-7)


@pytest.mark.parametrize("trainer_type", [Second_Order_Rollout, Second_Order_Weak])
@pytest.mark.parametrize("empty_kind", ["single_frame", "zero_rollouts"])
@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_rollout_loss_skips_simulation_and_decoding_when_all_windows_are_empty(
        trainer_type: type[Second_Order_Rollout], empty_kind: str, device: str) -> None:
    """Return zero losses instead of taking means of empty parameter groups."""
    harness = _TrainerHarness("MSE")
    grids: list[torch.Tensor] = [torch.tensor([0.0, 0.2, 1.0], device=device) for _ in range(2)]
    if empty_kind == "single_frame":
        grids = [grid[:1] for grid in grids]
    else:
        harness.n_rollouts = 0
    states: list[list[torch.Tensor]] = [
        [torch.full((grid.shape[0], 2), value, device=device, requires_grad=True)
         for value in (0.5, 0.8)] for grid in grids]
    targets: list[list[torch.Tensor]] = [
        [state.detach().unsqueeze(-1) for state in pair] for pair in states]
    decoder = _Decoder()

    losses: tuple[torch.Tensor, ...] = trainer_type._rollout_losses(
        harness, states, targets, grids, [grid.cpu().numpy() for grid in grids],
        decoder, 0.4, device)

    assert harness.latent_dynamics.calls == []
    assert decoder.frame_counts == []
    assert harness.metrics["rollout/batch_size"] == 0
    for loss in losses:
        torch.testing.assert_close(loss, torch.zeros(1, device=device), rtol=0.0, atol=0.0)
