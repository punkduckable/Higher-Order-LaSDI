"""Check Damped Spring solver dispatch, valid frames, and native coefficient gradients."""

# -------------------------------------------------------------------------------------------------
# Imports and Setup
# -------------------------------------------------------------------------------------------------

import os
import sys
from unittest.mock import Mock, patch

import numpy
import pytest
import torch

SRC: str = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.append(SRC)

from HLaSDI.LatentDynamics import DampedSpring, DampedSpring_weak
from HLaSDI.Schemas import DampedSpringLatentDynamicsConfig, DampedSpringWeakLatentDynamicsConfig
from HLaSDI.Utilities.SecondOrderSolvers import RK4, RK4_affine_batched


def _spring_model(weak: bool, block_size: int = 8) -> DampedSpring:
    """Build a trainable strong/weak model with two native coefficient dictionaries."""
    data: dict[str, object] = {
        "type": "spring_w" if weak else "spring",
        "rk4_affine_block_size": block_size,
        "trainable": True,
        "loss_weights": {"LD": 1.0, "coef": 1.0, "stab": 1.0},
        "interpolator": {
            "type": "GP",
            "GP": {
                "kernel": {
                    "type": "Matern", "length_scale": 1.0,
                    "length_scale_bounds": (1.0, 1.0e3), "nu": 2.5,
                },
                "constant_value": 1.0, "constant_value_bounds": (1.0e-3, 1.0e3),
                "alpha": 4.0e-4, "n_restarts_optimizer": 0, "random_state": 1,
            },
        },
    }
    model: DampedSpring
    if weak:
        data["spring_w"] = {
            "test_func_type": "PC-poly", "test_func_width": 0.5, "overlap": 0.5,
        }
        model = DampedSpring_weak(
            n_z=2, Uniform_t_Grid=False, n_p=1,
            config=DampedSpringWeakLatentDynamicsConfig.model_validate(data))
    else:
        data["spring"] = {"lstsq_reg": 0.0}
        model = DampedSpring(
            n_z=2, Uniform_t_Grid=False, n_p=1,
            config=DampedSpringLatentDynamicsConfig.model_validate(data))

    # Dense, non-symmetric matrices detect transposes and swapped displacement/velocity terms.
    for parameter in (0.2, 0.7):
        model.set_train_coefs([parameter], {
            "K": torch.tensor([[-0.4, 0.2], [-0.1, -parameter]], dtype=torch.float64),
            "C": torch.tensor([[-parameter, -0.1], [0.05, -0.3]], dtype=torch.float64),
            "b": torch.tensor([0.1, -parameter], dtype=torch.float64),
        }, device=torch.device("cpu"))
    return model


# -------------------------------------------------------------------------------------------------
# Solver dispatch and numerical agreement
# -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("weak", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("grid_backend", ["numpy", "tensor"])
@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))])
@pytest.mark.parametrize("block_size", [3, 8])
def test_spring_simulate_matches_scalar_values_and_gradients(
        weak: bool, dtype: torch.dtype, grid_backend: str, device: str, block_size: int) -> None:
    """One CUDA solve matches scalar RK4 for repeated parameters and unequal windows."""
    model: DampedSpring = _spring_model(weak, block_size)
    assert model.rk4_affine_block_size == block_size
    # Float64 coefficients follow the states; float32 rollouts test CPU/dtype transfers as well.
    if dtype == torch.float64:
        model.move_parameters_to_device(device)
    params: numpy.ndarray = numpy.array([[0.2], [0.7], [0.2]])
    grids: list[numpy.ndarray | torch.Tensor] = [
        torch.tensor([0.1, 0.17, 0.25, 0.31, 0.40, 0.48, 0.55, 0.66, 0.75, 0.82, 0.9, 1.0],
                     dtype=dtype, device=device),
        torch.tensor([0.4, 0.55, 0.8], dtype=dtype, device=device),
        torch.tensor([0.8], dtype=dtype, device=device),
    ]
    if grid_backend == "numpy":
        grids = [grid.cpu().numpy() for grid in grids]
    y0: torch.Tensor = torch.tensor([[0.3, -0.2], [-0.4, 0.5], [0.1, 0.2]],
                                   dtype=dtype, device=device, requires_grad=True)
    v0: torch.Tensor = torch.tensor([[0.1, 0.4], [0.2, -0.3], [-0.2, 0.1]],
                                   dtype=dtype, device=device, requires_grad=True)

    # Dispatch follows the initial states, not the coefficient storage or grid backend.
    with patch("HLaSDI.LatentDynamics.DampedSpring.RK4_affine_batched",
               wraps=RK4_affine_batched) as batched_solver, \
         patch("HLaSDI.LatentDynamics.DampedSpring.RK4", wraps=RK4) as scalar_solver:
        predictions: list[list[torch.Tensor]] = model.simulate(
            IC=[[y0[i], v0[i]] for i in range(3)], t_Grid=grids,
            params=params, time_domain=[numpy.array([])] * 3)
        assert batched_solver.call_count == (1 if device == "cuda" else 0)
        if device == "cuda":
            assert batched_solver.call_args.kwargs["block_size"] == block_size
        assert scalar_solver.call_count == (0 if device == "cuda" else 3)

    # Independent CPU solves are the reference. Coefficients stay shared between repeated rows.
    ys: torch.Tensor = y0.detach().cpu().clone().requires_grad_()
    vs: torch.Tensor = v0.detach().cpu().clone().requires_grad_()
    reference_grids: list[numpy.ndarray] = [
        grid.cpu().numpy() if isinstance(grid, torch.Tensor) else grid for grid in grids]
    expected: list[list[torch.Tensor]] = model.simulate(
        IC=[[ys[i], vs[i]] for i in range(3)], t_Grid=reference_grids,
        params=params, time_domain=[numpy.array([])] * 3)
    tolerance: float = 3.0e-5 if dtype == torch.float32 else 1.0e-11
    for i, (actual_pair, expected_pair) in enumerate(zip(predictions, expected)):
        for actual, reference in zip(actual_pair, expected_pair):
            assert actual.shape == (len(grids[i]), model.n_z)
            assert actual.dtype == dtype and actual.device == y0.device
            torch.testing.assert_close(actual.cpu(), reference, rtol=tolerance, atol=tolerance)

    # The longest window crosses a solver chunk boundary; only valid frames enter the loss.
    loss: torch.Tensor = sum(tensor.square().sum() for pair in predictions for tensor in pair)
    reference_loss: torch.Tensor = sum(tensor.square().sum() for pair in expected for tensor in pair)
    gradients: tuple[torch.Tensor, ...] = torch.autograd.grad(loss, (y0, v0, *model.parameters()))
    reference_gradients: tuple[torch.Tensor, ...] = torch.autograd.grad(
        reference_loss, (ys, vs, *model.parameters()))
    for actual, reference in zip(gradients, reference_gradients):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual.cpu(), reference.cpu(), rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("weak", [False, True])
def test_spring_numpy_states_use_scalar_rk4(weak: bool) -> None:
    """NumPy initial states keep their backend and the scalar reference solver."""
    model: DampedSpring = _spring_model(weak)
    grid: numpy.ndarray = numpy.array([0.0, 0.1, 0.3])
    state: numpy.ndarray = numpy.array([0.2, -0.1])
    with patch("HLaSDI.LatentDynamics.DampedSpring.RK4_affine_batched") as batched_solver:
        actual: list[numpy.ndarray] = model.simulate(
            IC=[[state, state]], t_Grid=[grid], params=numpy.array([[0.2]]),
            time_domain=[numpy.array([])])[0]
        batched_solver.assert_not_called()
    reference: list[torch.Tensor] = model.simulate(
        IC=[[torch.from_numpy(state), torch.from_numpy(state)]], t_Grid=[grid],
        params=numpy.array([[0.2]]), time_domain=[numpy.array([])])[0]
    for trajectory, expected in zip(actual, reference):
        assert isinstance(trajectory, numpy.ndarray)
        numpy.testing.assert_allclose(trajectory, expected.detach().numpy(), rtol=1.0e-12, atol=1.0e-12)


@pytest.mark.parametrize("weak", [False, True])
@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_spring_single_frame_windows_return_initial_states(weak: bool, device: str) -> None:
    """A batch with no RK intervals returns differentiable initial states."""
    model: DampedSpring = _spring_model(weak)
    states: torch.Tensor = torch.tensor([[0.1, 0.2], [-0.3, 0.4]], device=device, requires_grad=True)
    predictions: list[list[torch.Tensor]] = model.simulate(
        IC=[[state, state] for state in states],
        t_Grid=[torch.tensor([0.5], device=device)] * 2,
        params=numpy.array([[0.2], [0.7]]), time_domain=[numpy.array([])] * 2)
    for pair, state in zip(predictions, states):
        for trajectory in pair:
            torch.testing.assert_close(trajectory, state.unsqueeze(0), rtol=0.0, atol=0.0)
    sum(trajectory.sum() for pair in predictions for trajectory in pair).backward()
    torch.testing.assert_close(states.grad, torch.full_like(states, 2.0), rtol=0.0, atol=0.0)


# -------------------------------------------------------------------------------------------------
# Input validation and coefficient selection
# -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_spring_simulate_rejects_empty_grid(device: str) -> None:
    """Reject an empty window before padding or scalar integration."""
    model: DampedSpring = _spring_model(False)
    state: torch.Tensor = torch.tensor([0.1, 0.2], device=device)
    with pytest.raises(ValueError, match="nonempty"):
        model.simulate(IC=[[state, state]], t_Grid=[numpy.array([])],
                       params=numpy.array([[0.2]]), time_domain=[numpy.array([])])


@pytest.mark.parametrize("weak", [False, True])
def test_spring_simulate_accepts_empty_batch(weak: bool) -> None:
    """No rollout windows require no scalar or batched solver calls."""
    model: DampedSpring = _spring_model(weak)
    with patch("HLaSDI.LatentDynamics.DampedSpring.RK4_affine_batched") as batched_solver, \
         patch("HLaSDI.LatentDynamics.DampedSpring.RK4") as scalar_solver:
        assert model.simulate(IC=[], t_Grid=[], params=numpy.empty((0, 1)), time_domain=[]) == []
        batched_solver.assert_not_called()
        scalar_solver.assert_not_called()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("mismatch", ["grid_dtype", "state_dtype", "velocity_device", "mixed_batch"])
def test_spring_simulate_rejects_incompatible_cuda_inputs(mismatch: str) -> None:
    """Reject CUDA inputs that cannot share one affine solve."""
    model: DampedSpring = _spring_model(False)
    state: torch.Tensor = torch.tensor([0.1, 0.2], device="cuda")
    IC: list[list[torch.Tensor]] = [[state, state]]
    grids: list[torch.Tensor] = [torch.tensor([0.0, 0.2], device="cuda")]
    params: numpy.ndarray = numpy.array([[0.2]])
    message: str = "dtype and device"
    if mismatch == "grid_dtype":
        grids[0] = grids[0].double()
        message = "latent-state dtype"
    elif mismatch == "state_dtype":
        IC[0][1] = state.double()
    elif mismatch == "velocity_device":
        IC[0][1] = state.cpu()
    else:
        IC.insert(0, [state.cpu(), state.cpu()])
        grids.insert(0, grids[0].cpu())
        params = numpy.array([[0.7], [0.2]])
        message = "cannot be mixed"
    with pytest.raises(ValueError, match=message):
        model.simulate(IC=IC, t_Grid=grids, params=params,
                       time_domain=[numpy.array([])] * len(IC))


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))])
@pytest.mark.parametrize("sample", [False, True])
def test_spring_simulate_preserves_interpolated_coefficient_selection(
        device: str, sample: bool) -> None:
    """Training rows use native tensors; unseen rows use the requested mean or sample."""
    model: DampedSpring = _spring_model(False)
    model.interpolator = Mock()
    model.interpolator.mean.return_value = model.get_train_coefs([0.2])
    model.interpolator.sample.return_value = model.get_train_coefs([0.7])
    state: torch.Tensor = torch.zeros(2, dtype=torch.float64, device=device)
    grid: numpy.ndarray = numpy.array([0.0, 0.1, 0.3])
    predictions: list[list[torch.Tensor]] = model.simulate(
        IC=[[state, state]] * 2, t_Grid=[grid] * 2,
        params=numpy.array([[0.2], [0.9]]), time_domain=[numpy.array([])] * 2, sample=sample)
    assert model.interpolator.mean.call_count == (0 if sample else 1)
    assert model.interpolator.sample.call_count == (1 if sample else 0)
    selected: list[torch.Tensor] = model.simulate(
        IC=[[state, state]], t_Grid=[grid], params=numpy.array([[0.7 if sample else 0.2]]),
        time_domain=[numpy.array([])])[0]
    for actual, reference in zip(predictions[1], selected):
        torch.testing.assert_close(actual, reference, rtol=1.0e-12, atol=1.0e-12)
