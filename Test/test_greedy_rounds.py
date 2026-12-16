"""Check the transition from greedy-sampling rounds to final uninterrupted training."""

import importlib
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

SRC: str = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.append(SRC)

from HLaSDI.Enums import NextStep
from HLaSDI.Trainer.Trainer import Trainer


def _trainer(tmp_path: Path) -> Trainer:
    """Build base training state with mocked optimization and checkpoint loading."""
    trainer: Trainer = Trainer.__new__(Trainer)
    trainer.U_Train = [[]]
    trainer.param_space = SimpleNamespace(n_train=lambda: 1)
    trainer.noise_ratio = 0.0
    trainer.config = SimpleNamespace(profiler_epoch=None)
    trainer.metrics_path = str(tmp_path / "metrics.jsonl")
    trainer.encoder_decoder = object()
    trainer.Iterate = Mock()
    trainer.Load_Checkpoint = Mock(return_value=(trainer.encoder_decoder, 0))
    trainer.apply_noise_to_U_Train = Mock()
    return trainer


@pytest.mark.parametrize(
    "start_iter,n_iter,max_iter,max_greedy_iter,rounds,sample_epochs",
    [
        (0, 3, 12, 7, [(0, 3), (3, 6), (6, 12)], [3, 6]),
        (0, 3, 12, 6, [(0, 3), (3, 6), (6, 12)], [3, 6]),
        (0, 3, 12, 2, [(0, 12)], []),
        (0, 3, 12, 12, [(0, 3), (3, 6), (6, 9), (9, 12)], [3, 6, 9]),
        (0, 3, 10, 10, [(0, 3), (3, 6), (6, 9), (9, 10)], [3, 6, 9]),
        (0, 3, 10, 9, [(0, 3), (3, 6), (6, 9), (9, 10)], [3, 6, 9]),
        (5, 3, 12, 7, [(5, 12)], []),
        (9, 3, 12, 7, [(9, 12)], []),
        (12, 3, 12, 7, [], []),
    ],
)
def test_workflow_preserves_sampling_boundaries_and_extends_final_round(
    start_iter: int,
    n_iter: int,
    max_iter: int,
    max_greedy_iter: int,
    rounds: list[tuple[int, int]],
    sample_epochs: list[int],
    tmp_path: Path,
) -> None:
    """Keep inclusive sampling boundaries and never sample after the training budget."""
    module: ModuleType = importlib.import_module("scripts.training.run_experiment")
    trainer: Trainer = _trainer(tmp_path)
    trainer.restart_iter = start_iter
    trainer.n_iter = n_iter
    trainer.max_iter = max_iter
    trainer.max_greedy_iter = max_greedy_iter
    sampled_at: list[int] = []

    def sample(current: Trainer) -> NextStep:
        """Record the completed epoch and request data for a new training point."""
        sampled_at.append(current.restart_iter)
        return NextStep.RunSample

    sampler: SimpleNamespace = SimpleNamespace(
        Sample=Mock(side_effect=sample),
        Generate_Training_Data=Mock(return_value=NextStep.Train),
    )
    module.step(trainer, sampler, NextStep.Train, {})

    assert trainer.restart_iter == max_iter
    assert [
        (call.kwargs["start_iter"], call.kwargs["end_iter"])
        for call in trainer.Iterate.call_args_list
    ] == rounds
    assert sampled_at == sample_epochs
    assert sampler.Generate_Training_Data.call_count == len(sample_epochs)
    assert trainer.Load_Checkpoint.call_count == len(rounds)


def test_extended_round_applies_training_noise_only_once(tmp_path: Path) -> None:
    """Do not redraw training-data noise at former round boundaries in the final round."""
    trainer: Trainer = _trainer(tmp_path)
    trainer.restart_iter = 6
    trainer.n_iter = 3
    trainer.max_iter = 15
    trainer.max_greedy_iter = 7
    trainer.noise_ratio = 0.1

    trainer.train()

    trainer.apply_noise_to_U_Train.assert_called_once_with()
    trainer.Iterate.assert_called_once_with(start_iter=6, end_iter=15)
    trainer.Load_Checkpoint.assert_called_once_with()
    assert trainer.restart_iter == 15
