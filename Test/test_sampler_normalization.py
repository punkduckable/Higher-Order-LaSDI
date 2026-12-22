"""Check that training normalization does not use held-out trajectories."""

import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy
import pytest
import torch

SRC: str = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.append(SRC)

from HLaSDI.Enums import NextStep
from HLaSDI.Sample.Sampler import Sampler
from HLaSDI.Schemas import BaseSamplerConfig
from HLaSDI.Trainer.Trainer import Trainer


@pytest.mark.parametrize("n_train", [1, 4, 5])
def test_initial_normalization_uses_training_data_for_every_training_set_size(
        n_train: int) -> None:
    """Ignore a large-amplitude held-out trajectory when setting encoder input scales."""
    train_parameters: numpy.ndarray = numpy.arange(n_train, dtype=numpy.float64).reshape(-1, 1)
    test_parameters: numpy.ndarray = numpy.arange(n_train + 1, dtype=numpy.float64).reshape(-1, 1)
    base: torch.Tensor = torch.arange(1, 7, dtype=torch.float32).reshape(3, 2)
    raw_training: list[list[torch.Tensor]] = [
        [base + i, 2.0 * base - i] for i in range(n_train)]
    # The held-out displacement has a different mean and scale from all training data.
    raw_testing: list[list[torch.Tensor]] = raw_training + [[1000.0 * base, -500.0 * base]]
    grids: list[torch.Tensor] = [torch.arange(3, dtype=torch.float32) for _ in raw_testing]
    pooled_displacement: torch.Tensor = torch.cat([pair[0].double().flatten() for pair in raw_training])
    expected_mean: float = float(pooled_displacement.mean().item())
    expected_std: float = float(pooled_displacement.std(unbiased=False).item())

    trainer: Trainer = Trainer.__new__(Trainer)
    trainer.normalization_enabled = True
    trainer.data_mean = None
    trainer.data_std = None
    trainer.device = "cpu"
    trainer.U_Train = []
    trainer.U_Test = []
    trainer.t_Train = []
    trainer.t_Test = []
    trainer.param_space = SimpleNamespace(
        train_space=train_parameters, test_space=test_parameters,
        n_train=lambda: n_train, n_test=lambda: len(test_parameters))
    trainer.physics = SimpleNamespace(generate_solutions=Mock(return_value=(
        [[component.clone() for component in pair] for pair in raw_testing], grids)))
    trainer.encoder_decoder = torch.nn.Linear(2, 2)
    trainer.encoder_decoder.Encode = Mock(side_effect=lambda *frames: frames)
    trainer.latent_dynamics = SimpleNamespace(initialize_coefficients=Mock())
    trainer.set_normalization_stats_from_training = Mock(wraps=trainer.set_normalization_stats_from_training)
    trainer.set_normalization_stats_from_test = Mock(side_effect=AssertionError(
        "Testing trajectories must not determine training normalization."))
    sampler: Sampler = Sampler(requires_stochastic_LD=False, config=BaseSamplerConfig(type="test"))

    assert sampler.Generate_Training_Data(trainer) is NextStep.Train

    trainer.set_normalization_stats_from_training.assert_called_once_with()
    trainer.set_normalization_stats_from_test.assert_not_called()
    assert [float(mean.item()) for mean in trainer.data_mean] == pytest.approx(
        [expected_mean, 0.0], rel=1.0e-6, abs=1.0e-7)
    assert [float(std.item()) for std in trainer.data_std] == pytest.approx(
        [expected_std, expected_std], rel=1.0e-6, abs=1.0e-7)

    # Both datasets and coefficient initialization must use the training-derived scales.
    for actual, reference in zip(trainer.U_Test, raw_testing):
        torch.testing.assert_close(actual[0], (reference[0] - expected_mean) / expected_std,
                                   rtol=1.0e-6, atol=1.0e-7)
        torch.testing.assert_close(actual[1], reference[1] / expected_std,
                                   rtol=1.0e-6, atol=1.0e-7)
    for i, actual in enumerate(trainer.U_Train):
        for component in range(2):
            torch.testing.assert_close(actual[component], trainer.U_Test[i][component])
            encoded_input: torch.Tensor = trainer.encoder_decoder.Encode.call_args_list[i].args[component]
            torch.testing.assert_close(encoded_input, actual[component])
    trainer.latent_dynamics.initialize_coefficients.assert_called_once()
