"""Check checkpoint state, gradient clearing, and metrics in all four trainers."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy
import pytest
import torch

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.append(SRC)

from HLaSDI.LatentDynamics import LD_Loss_Container
from HLaSDI.Trainer.First_Order_Rollout import First_Order_Rollout
from HLaSDI.Trainer.First_Order_Weak import First_Order_Weak
from HLaSDI.Trainer.Second_Order_Rollout import Second_Order_Rollout
from HLaSDI.Trainer.Second_Order_Weak import Second_Order_Weak
from HLaSDI.Trainer.Trainer import Trainer


class _Autoencoder(torch.nn.Module):
    """Apply one trainable scale in the encoder and decoder."""

    def __init__(self) -> None:
        """Set a fixed initial scale for deterministic training."""
        super().__init__()
        self.trainable: bool = True
        self.scale: torch.nn.Parameter = torch.nn.Parameter(torch.tensor(0.5))

    def Encode(self, *states: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Scale each state without changing its shape."""
        return tuple(state * self.scale for state in states)

    def Decode(self, *states: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Scale each latent state without changing its shape."""
        return tuple(state * self.scale for state in states)


class _Dynamics(torch.nn.Module):
    """Supply a trainable loss with a known best epoch."""

    def __init__(self, offsets: dict[int, float]) -> None:
        """Store loss offsets and record the state used by each forward pass."""
        super().__init__()
        self.trainable: bool = True
        self.coefficient: torch.nn.Parameter = torch.nn.Parameter(torch.tensor(0.5))
        self.offsets: dict[int, float] = offsets
        self.states: dict[int, tuple[float, float]] = {}
        self.steps_in_round: list[int] = []

    def move_parameters_to_device(self, device: torch.device | str) -> None:
        """Move the small dynamics model before optimizer construction."""
        self.to(device)

    def compute_losses(
        self,
        Latent_States: list[list[torch.Tensor]],
        t_Grid: list[torch.Tensor],
        step_in_round: int,
        params: numpy.ndarray,
    ) -> LD_Loss_Container:
        """Record the round-local count and make the middle epoch the best epoch."""
        scale: float = float(Latent_States[0][0][0, 0].detach().item())
        coefficient: float = float(self.coefficient.detach().item())
        self.states[step_in_round] = (scale, coefficient)
        self.steps_in_round.append(step_in_round)
        loss: torch.Tensor = self.coefficient.square() + self.offsets[step_in_round]
        return LD_Loss_Container(
            losses={"coef": loss},
            weights={"coef": 1.0},
            params=params,
            metrics={"loss/coef/total": loss.detach()},
        )

    def export(self) -> dict[str, torch.Tensor]:
        """Return the coefficient state without gradients."""
        return {"coefficient": self.coefficient.detach().cpu().clone()}

    def load(self, state: dict[str, torch.Tensor]) -> None:
        """Restore the coefficient selected by the base trainer's checkpoint loader."""
        with torch.no_grad():
            self.coefficient.copy_(state["coefficient"])


def _skip_weak_setup(self: First_Order_Weak | Second_Order_Weak) -> None:
    """Skip test functions because this test uses no weak residuals."""


def _trainer(
    trainer_type: type[Trainer], warmup_epochs: int, tmp_path: Path
) -> Trainer:
    """Build a one-parameter trainer without physics or configuration setup."""
    trainer: Trainer = trainer_type.__new__(trainer_type)
    trainer.n_IC = 1 if issubclass(trainer_type, First_Order_Rollout) else 2
    trainer.encoder_decoder = _Autoencoder()
    trainer.latent_dynamics = _Dynamics({0: 2.0, 1: 0.0, 2: 4.0})
    trainer.param_space = SimpleNamespace(
        n_train=lambda: 1, train_space=numpy.array([[0.25]])
    )
    trainer.physics = SimpleNamespace(Uniform_t_Grid=True)
    trainer.U_Train = [[torch.full((5, 1), float(j + 1)) for j in range(trainer.n_IC)]]
    trainer.t_Train = [torch.linspace(0.0, 1.0, 5)]
    trainer.device = "cpu"
    trainer.lr = 0.01
    trainer.gradient_clip = 100.0
    trainer.warmup_epochs = warmup_epochs
    trainer.noise_ratio = 0.0
    trainer.max_iter = 8
    trainer.p_rollout_init = trainer.max_p_rollout = 1.0
    trainer.dp_per_update = 0.1
    trainer.rollout_update_freq = 1
    trainer.p_IC_rollout_init = trainer.max_p_IC_rollout = 1.0
    trainer.IC_dp_per_update = 0.1
    trainer.IC_rollout_update_freq = 1
    trainer.loss_weights = {
        "recon": 1.0, "rollout": 0.0, "IC_rollout": 0.0,
        "consistency": 0.0, "chain_rule": 0.0,
    }
    trainer.loss_types = {key: "MSE" for key in trainer.loss_weights}
    trainer.config = SimpleNamespace(profiler_epoch=None)
    trainer._metrics_cache = []
    trainer.metrics_path = str(tmp_path / "metrics.jsonl")
    trainer.checkpoint_path = str(tmp_path / "checkpoint.pt")

    # Seed stale gradients to check clearing on the first epoch as well as later epochs.
    trainer.encoder_decoder.scale.grad = torch.tensor(123.0)
    trainer.latent_dynamics.coefficient.grad = torch.tensor(123.0)
    return trainer


@pytest.mark.parametrize(
    "trainer_type",
    [First_Order_Rollout, First_Order_Weak, Second_Order_Rollout, Second_Order_Weak],
)
@pytest.mark.parametrize("warmup_epochs", [0, 1])
@pytest.mark.parametrize("start_iter", [0, 5])
def test_checkpoint_matches_current_loss_before_optimizer_update(
    trainer_type: type[Trainer], warmup_epochs: int, start_iter: int,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Save the middle epoch's scored state and log one complete row per epoch."""
    monkeypatch.setattr(First_Order_Weak, "_prepare_weak_form_data", _skip_weak_setup)
    monkeypatch.setattr(Second_Order_Weak, "_prepare_weak_form_data", _skip_weak_setup)
    trainer: Trainer = _trainer(trainer_type, warmup_epochs, tmp_path)

    trainer.Iterate(start_iter=start_iter, end_iter=start_iter + 3)

    rows: list[dict] = [json.loads(line) for line in Path(trainer.metrics_path).read_text().splitlines()]
    assert [row["epoch"] for row in rows] == list(range(start_iter + 1, start_iter + 4))
    assert trainer.latent_dynamics.steps_in_round == [0, 1, 2]
    metrics: dict[int, dict[str, float]] = {
        row["epoch"]: {key: value for record in row["metrics"] for key, value in record.items()}
        for row in rows
    }
    checkpoint: dict = torch.load(trainer.checkpoint_path, weights_only=True)
    assert checkpoint["iteration number"] == trainer.best_epoch == start_iter + 1

    saved_scale: float = checkpoint["EncoderDecoder_state_dict"]["scale"].item()
    saved_coefficient: float = checkpoint["latent_dynamics"]["coefficient"].item()
    assert (saved_scale, saved_coefficient) == pytest.approx(trainer.latent_dynamics.states[1])
    assert saved_scale != pytest.approx(trainer.encoder_decoder.scale.item())
    assert saved_coefficient != pytest.approx(trainer.latent_dynamics.coefficient.item())

    data_energy: float = sum(float(field.square().mean().item()) for field in trainer.U_Train[0])
    saved_loss: float = data_energy * (1.0 - saved_scale**2)**2 + saved_coefficient**2
    assert saved_loss == pytest.approx(metrics[start_iter + 2]["loss/total"], rel=1.0e-6, abs=1.0e-7)
    assert metrics[start_iter + 2]["loss/total"] < min(
        metrics[start_iter + 1]["loss/total"], metrics[start_iter + 3]["loss/total"]
    )

    for step_in_round, (scale, coefficient) in trainer.latent_dynamics.states.items():
        row_metrics: dict[str, float] = metrics[start_iter + step_in_round + 1]
        encoder_gradient: float = abs(4.0 * data_energy * scale * (scale**2 - 1.0))
        dynamics_gradient: float = abs(2.0 * coefficient)
        raw_norm: float = (encoder_gradient**2 + dynamics_gradient**2)**0.5
        assert row_metrics["grad_norm/encoder_decoder/raw"] == pytest.approx(encoder_gradient, rel=1.0e-6)
        assert row_metrics["grad_norm/latent_dynamics/raw"] == pytest.approx(dynamics_gradient, rel=1.0e-6)
        assert row_metrics["grad_norm/raw"] == pytest.approx(raw_norm, rel=1.0e-6)
        assert row_metrics["grad_norm/actual"] == pytest.approx(raw_norm, rel=1.0e-6)
        assert row_metrics["time/backwards"] >= 0.0
        assert row_metrics["time/step"] >= row_metrics["time/backwards"]


@pytest.mark.parametrize(
    "trainer_type",
    [First_Order_Rollout, First_Order_Weak, Second_Order_Rollout, Second_Order_Weak],
)
def test_latent_dynamics_step_resets_each_round_without_resetting_global_epochs(
    trainer_type: type[Trainer], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Restart the LD counter in two rounds while checkpoint and metric epochs stay global."""
    monkeypatch.setattr(First_Order_Weak, "_prepare_weak_form_data", _skip_weak_setup)
    monkeypatch.setattr(Second_Order_Weak, "_prepare_weak_form_data", _skip_weak_setup)
    trainer: Trainer = _trainer(trainer_type, 1, tmp_path)

    trainer.Iterate(start_iter=2, end_iter=5)
    assert trainer.best_epoch == 3
    trainer.Iterate(start_iter=5, end_iter=8)

    assert trainer.latent_dynamics.steps_in_round == [0, 1, 2, 0, 1, 2]
    rows: list[dict] = [json.loads(line) for line in Path(trainer.metrics_path).read_text().splitlines()]
    assert [row["epoch"] for row in rows] == [3, 4, 5, 6, 7, 8]
    checkpoint: dict = torch.load(trainer.checkpoint_path, weights_only=True)
    assert checkpoint["iteration number"] == trainer.best_epoch == 6


@pytest.mark.parametrize(
    "trainer_type",
    [First_Order_Rollout, First_Order_Weak, Second_Order_Rollout, Second_Order_Weak],
)
def test_final_round_keeps_round_local_steps_and_restores_best_checkpoint(
    trainer_type: type[Trainer], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run beyond n_iter without optimizer resets and keep final-round checkpoint selection."""
    monkeypatch.setattr(First_Order_Weak, "_prepare_weak_form_data", _skip_weak_setup)
    monkeypatch.setattr(Second_Order_Weak, "_prepare_weak_form_data", _skip_weak_setup)
    trainer: Trainer = _trainer(trainer_type, 3, tmp_path)
    trainer.restart_iter = 2
    trainer.n_iter = 2
    trainer.max_greedy_iter = 3
    trainer.latent_dynamics.offsets = {0: 2.0, 1: 0.0, 2: 4.0, 3: 0.0, 4: 4.0, 5: 6.0}

    # Warmup is longer than n_iter, so a normal round could not produce a checkpoint.
    # The extended round must use its full length when checking eligibility.
    trainer.train()

    assert trainer.restart_iter == 8
    assert trainer.latent_dynamics.steps_in_round == [0, 1, 2, 3, 4, 5]
    assert trainer.best_epoch == 5
    rows: list[dict] = [json.loads(line) for line in Path(trainer.metrics_path).read_text().splitlines()]
    assert [row["epoch"] for row in rows] == [3, 4, 5, 6, 7, 8]
    assert trainer.optimizer.state[trainer.encoder_decoder.scale]["step"].item() == 6
    assert trainer.optimizer.param_groups[0]["lr"] == pytest.approx(trainer.lr)
    assert (
        trainer.encoder_decoder.scale.item(), trainer.latent_dynamics.coefficient.item()
    ) == pytest.approx(trainer.latent_dynamics.states[3])
