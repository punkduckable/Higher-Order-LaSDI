import inspect
import os
import sys
from unittest.mock import patch

import numpy
import pytest
import torch

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.append(SRC)

from HLaSDI.LatentDynamics import LatentDynamics, SOME, SOME_weak, CABLE, CABLE_weak, DampedSpring, DampedSpring_weak, SINDy, SINDy_weak, SwitchSINDy, SwitchSINDy_weak
from HLaSDI.Schemas import (
    SOMELatentDynamicsConfig,
    CABLELatentDynamicsConfig,
    DampedSpringLatentDynamicsConfig,
    DampedSpringWeakLatentDynamicsConfig,
    SINDyLatentDynamicsConfig,
    SINDyWeakLatentDynamicsConfig,
    SwitchSINDyLatentDynamicsConfig,
    SwitchSINDyWeakLatentDynamicsConfig,
    WeakCABLELatentDynamicsConfig,
    WeakSOMELatentDynamicsConfig,
)


def _gp_interpolator_config():
    return {
        "type": "GP",
        "GP": {
            "kernel": {
                "type": "Matern",
                "length_scale": 1.0,
                "length_scale_bounds": (1.0, 1.0e3),
                "nu": 2.5,
            },
            "constant_value": 1.0,
            "constant_value_bounds": (1.0e-3, 1.0e3),
            "alpha": 4.0e-4,
            "n_restarts_optimizer": 10,
            "random_state": 1,
        },
    }


def _sindy_config(trainable=True):
    return SINDyLatentDynamicsConfig.model_validate({
        "type": "sindy",
        "interpolator": _gp_interpolator_config(),
        "trainable": trainable,
        "loss_weights": {"LD": 1.0, "coef": 1.0, "stab": 1.0},
        "sindy": {"lstsq_reg": 0.0},
    })


def _sindy_w_config(trainable=True):
    return SINDyWeakLatentDynamicsConfig.model_validate({
        "type": "sindy_w",
        "interpolator": _gp_interpolator_config(),
        "trainable": trainable,
        "loss_weights": {"LD": 1.0, "coef": 1.0, "stab": 1.0},
        "sindy_w": {"test_func_type": "PC-poly", "test_func_width": 0.5, "overlap": 0.5},
    })


def _spring_config(trainable=True):
    return DampedSpringLatentDynamicsConfig.model_validate({
        "type": "spring",
        "rk4_affine_block_size": 8,
        "interpolator": _gp_interpolator_config(),
        "trainable": trainable,
        "loss_weights": {"LD": 1.0, "coef": 1.0, "stab": 1.0},
        "spring": {"lstsq_reg": 0.0},
    })


def _spring_w_config(trainable=True):
    return DampedSpringWeakLatentDynamicsConfig.model_validate({
        "type": "spring_w",
        "rk4_affine_block_size": 8,
        "interpolator": _gp_interpolator_config(),
        "trainable": trainable,
        "loss_weights": {"LD": 1.0, "coef": 1.0, "stab": 1.0},
        "spring_w": {"test_func_type": "PC-poly", "test_func_width": 0.5, "overlap": 0.5},
    })


def _switch_config(trainable=True):
    return SwitchSINDyLatentDynamicsConfig.model_validate({
        "type": "switch",
        "interpolator": _gp_interpolator_config(),
        "trainable": trainable,
        "loss_weights": {"LD": 1.0, "coef": 1.0, "stab": 1.0},
        "switch": {"lstsq_reg": 0.0},
    })


def _switch_w_config(trainable=True):
    return SwitchSINDyWeakLatentDynamicsConfig.model_validate({
        "type": "switch_w",
        "interpolator": _gp_interpolator_config(),
        "trainable": trainable,
        "loss_weights": {"LD": 1.0, "coef": 1.0, "stab": 1.0},
        "switch_w": {"test_func_type": "PC-poly", "test_func_width": 0.5, "overlap": 0.5},
    })


def _cable_config(trainable=True, n_active=2):
    return CABLELatentDynamicsConfig.model_validate({
        "type": "cable",
        "trainable": trainable,
        "loss_weights": {"LD": 1.0, "coef": 1.0, "diversity": 1.0, "tail": 1.0},
        "cable": {
            "n_experts": 2,
            "n_active": n_active,
            "hidden_widths": [2],
            "activations": ["tanh"],
            "use_biases": True,
            "coef_norm": "l2",
            "use_mask": False,
        },
    })


def _cable_config_with_settings(trainable=True, n_active=2, **settings):
    cable_settings = {
        "n_experts": 2,
        "n_active": n_active,
        "hidden_widths": [2],
        "activations": ["tanh"],
        "use_biases": True,
        "coef_norm": "l2",
        "use_mask": False,
    }
    cable_settings.update(settings)
    return CABLELatentDynamicsConfig.model_validate({
        "type": "cable",
        "trainable": trainable,
        "loss_weights": {"LD": 1.0, "coef": 1.0, "diversity": 1.0, "tail": 1.0},
        "cable": cable_settings,
    })


def _some_config_with_settings(trainable=True, n_active=2, **settings):
    some_settings = {
        "n_experts_D": 2,
        "n_experts_V": 2,
        "n_active_D": n_active,
        "n_active_V": n_active,
        "hidden_widths": [2],
        "activations": ["tanh"],
        "use_biases": True,
        "coef_norm": "l2",
        "use_mask": False,
    }
    some_settings.update(settings)
    return SOMELatentDynamicsConfig.model_validate({
        "type": "some",
        "rk4_affine_block_size": 8,
        "trainable": trainable,
        "loss_weights": {"LD": 1.0, "coef": 1.0, "diversity/D": 1.0, "diversity/V": 1.0, "tail/D": 1.0, "tail/V": 1.0},
        "some": some_settings,
    })


def _some_w_config(trainable=True, n_active=2, **settings):
    some_settings = {
        "n_experts_D": 2,
        "n_experts_V": 2,
        "n_active_D": n_active,
        "n_active_V": n_active,
        "hidden_widths": [2],
        "activations": ["tanh"],
        "use_biases": True,
        "coef_norm": "l2",
        "use_mask": False,
    }
    some_settings.update(settings)
    return WeakSOMELatentDynamicsConfig.model_validate({
        "type": "some_w",
        "rk4_affine_block_size": 8,
        "trainable": trainable,
        "loss_weights": {"LD": 1.0, "coef": 1.0, "diversity/D": 1.0, "diversity/V": 1.0, "tail/D": 1.0, "tail/V": 1.0},
        "some": some_settings,
        "weak": {"test_func_type": "PC-poly", "test_func_width": 0.5, "overlap": 0.5},
    })


def _cable_w_config(trainable=True, n_active=2):
    return WeakCABLELatentDynamicsConfig.model_validate({
        "type": "cable_w",
        "trainable": trainable,
        "loss_weights": {"LD": 1.0, "coef": 1.0, "diversity": 1.0, "tail": 1.0},
        "cable": {
            "n_experts": 2,
            "n_active": n_active,
            "hidden_widths": [2],
            "activations": ["tanh"],
            "use_biases": True,
            "coef_norm": "l2",
            "use_mask": False,
        },
        "weak": {"test_func_type": "PC-poly", "test_func_width": 0.5, "overlap": 0.5},
    })


def _zero_cable_gate(ld):
    for layer in ld.w.layers:
        torch.nn.init.zeros_(layer.weight)
        torch.nn.init.zeros_(layer.bias)


def _zero_some_gate(ld):
    _zero_cable_gate(ld)


def _loss_metric_keys(metrics):
    return {key for key in metrics if key.startswith("loss/")}


def _assert_loss_metrics_have_total_suffix(metrics):
    for key in _loss_metric_keys(metrics):
        assert key.endswith("/total")


def test_cable_rhs_can_use_latent_state_in_gate_inputs():
    params = numpy.array([[0.25]])
    t = torch.tensor([0.0, 1.0], dtype=torch.float64)
    z = torch.tensor([[-1.0], [1.0]], dtype=torch.float64)

    ld = CABLE(
        n_z=1,
        Uniform_t_Grid=True,
        n_p=1,
        config=_cable_config_with_settings(use_z_in_gate=True, hidden_widths=[1]),
    )
    with torch.no_grad():
        first, second = ld.w.layers
        first.weight.zero_()
        first.bias.zero_()
        second.weight.zero_()
        second.bias.zero_()
        # Gate inputs are [tau, params, z]. Make the logits depend only on z.
        first.weight[0, -1] = 1.0
        second.weight[0, 0] = 1.0
        second.weight[1, 0] = -1.0
    ld.unmasked_A = torch.zeros((2, 1, 1), dtype=torch.float32, requires_grad=True)
    ld.unmasked_b = torch.tensor([[[0.0]], [[1.0]]], dtype=torch.float32, requires_grad=True)

    rhs = ld.RHS(Z=[[z]], t_Grid=[t], params=params)[0]

    hidden = torch.tanh(z[:, 0].to(dtype=torch.float32))
    expected_weights = torch.softmax(torch.stack([hidden, -hidden], dim=1), dim=1)
    expected = expected_weights[:, 1].to(dtype=z.dtype).reshape(-1, 1)
    assert isinstance(rhs, torch.Tensor)
    assert rhs.shape == z.shape
    assert torch.allclose(rhs, expected)
    assert rhs[0, 0] > rhs[1, 0]


def test_some_rhs_matches_uniform_mixture_of_second_order_experts():
    params = numpy.array([[0.25]])
    t = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)
    z = torch.tensor([[0.0], [1.0], [2.0]], dtype=torch.float64)
    dz = torch.tensor([[3.0], [4.0], [5.0]], dtype=torch.float64)

    ld = SOME(n_z=1, Uniform_t_Grid=True, n_p=1, config=_some_config_with_settings())
    _zero_some_gate(ld)
    ld.unmasked_K = torch.tensor([[[1.0]], [[3.0]]], dtype=torch.float32, requires_grad=True)
    ld.unmasked_C = torch.tensor([[[5.0]], [[7.0]]], dtype=torch.float32, requires_grad=True)
    ld.unmasked_b = torch.tensor([[[10.0]], [[20.0]]], dtype=torch.float32, requires_grad=True)

    rhs = ld.RHS(Z=[[z, dz]], t_Grid=[t], params=params)[0]

    expected = 2.0*z + 6.0*dz + 15.0
    assert isinstance(rhs, torch.Tensor)
    assert rhs.dtype == z.dtype
    assert rhs.shape == z.shape
    assert torch.allclose(rhs, expected)


def test_some_rhs_uses_independent_displacement_and_velocity_gates():
    params = numpy.array([[0.25]])
    t = torch.tensor([0.0], dtype=torch.float64)
    z = torch.tensor([[7.0]], dtype=torch.float64)
    dz = torch.tensor([[11.0]], dtype=torch.float64)

    ld = SOME(
        n_z=1,
        Uniform_t_Grid=True,
        n_p=1,
        config=_some_config_with_settings(
            n_experts_D=2,
            n_experts_V=3,
            n_active_D=1,
            n_active_V=1,
            hidden_widths=[1],
        ),
    )
    _zero_some_gate(ld)
    with torch.no_grad():
        ld.w.layers[-1].bias.copy_(torch.tensor([20.0, -20.0, -20.0, 20.0, -20.0]))
    ld.unmasked_K = torch.tensor([[[2.0]], [[100.0]]], dtype=torch.float32, requires_grad=True)
    ld.unmasked_C = torch.tensor([[[100.0]], [[5.0]], [[100.0]]], dtype=torch.float32, requires_grad=True)
    ld.unmasked_b = torch.tensor([[[3.0]], [[100.0]]], dtype=torch.float32, requires_grad=True)

    rhs, weights_D, weights_V = ld._evaluate_rhs(
        Z=z,
        dZ_dt=dz,
        t_Grid=t,
        params=params[0],
        t0=0.0,
        t_span=1.0,
    )

    assert weights_D.shape == (1, 2)
    assert weights_V.shape == (1, 3)
    assert torch.argmax(weights_D, dim=1).item() == 0
    assert torch.argmax(weights_V, dim=1).item() == 1
    assert torch.allclose(rhs, torch.tensor([[72.0]], dtype=torch.float64))


def test_some_tail_losses_handle_displacement_and_velocity_pools_independently():
    params = numpy.array([[0.25]])
    t = torch.linspace(0.0, 1.0, 5)
    z = torch.zeros((5, 1))
    dz = torch.zeros((5, 1))

    ld = SOME(
        n_z=1,
        Uniform_t_Grid=True,
        n_p=1,
        config=_some_config_with_settings(
            n_experts_D=2,
            n_experts_V=3,
            n_active_D=2,
            n_active_V=1,
        ),
    )
    _zero_some_gate(ld)
    ld.unmasked_K = torch.zeros((2, 1, 1), dtype=torch.float32, requires_grad=True)
    ld.unmasked_C = torch.zeros((3, 1, 1), dtype=torch.float32, requires_grad=True)
    ld.unmasked_b = torch.zeros((2, 1, 1), dtype=torch.float32, requires_grad=True)

    result = ld.compute_losses(
        Latent_States=[[z, dz]],
        t_Grid=[t],
        step_in_round=0,
        params=params,
    )

    # All displacement experts are active, so that pool has no tail. The uniform velocity gate
    # leaves mass 2/3 outside its top-one set, giving a squared tail penalty of 4/9. The public
    # The two pool penalties remain independent objective terms.
    assert torch.allclose(result.losses["tail/D"], torch.tensor(0.0))
    assert torch.allclose(result.losses["tail/V"], torch.tensor(4.0/9.0))
    assert torch.allclose(result.metrics["loss/tail/D"], torch.tensor(0.0))
    assert torch.allclose(result.metrics["loss/tail/V"], torch.tensor(4.0/9.0))
    assert torch.allclose(ld.last_tail_mass_loss_D, torch.tensor(0.0))
    assert torch.allclose(ld.last_tail_mass_loss_V, torch.tensor(4.0/9.0))


def test_some_compute_losses_differentiates_velocity_on_nonuniform_grid():
    params = numpy.array([[0.25]])
    t = torch.tensor([0.0, 0.1, 0.4, 1.0], dtype=torch.float64)
    z = t.reshape(-1, 1)
    dz = torch.zeros((4, 1), dtype=torch.float64)

    ld = SOME(n_z=1, Uniform_t_Grid=False, n_p=1, config=_some_config_with_settings())
    _zero_some_gate(ld)
    ld.unmasked_K = torch.zeros((2, 1, 1), dtype=torch.float32, requires_grad=True)
    ld.unmasked_C = torch.zeros((2, 1, 1), dtype=torch.float32, requires_grad=True)
    ld.unmasked_b = torch.zeros((2, 1, 1), dtype=torch.float32, requires_grad=True)

    losses = ld.compute_losses(Latent_States=[[z, dz]], t_Grid=[t], step_in_round=0, params=params).losses

    assert torch.allclose(losses["LD"], torch.tensor(0.0, dtype=torch.float64), atol=1.0e-14)


def test_some_simulate_integrates_constant_uniform_expert_mixture_torch_inputs():
    params = numpy.array([[0.25]])
    t = numpy.array([0.0, 0.25, 0.5])
    z0 = torch.tensor([1.0], dtype=torch.float64)
    dz0 = torch.tensor([2.0], dtype=torch.float64)

    ld = SOME(n_z=1, Uniform_t_Grid=True, n_p=1, config=_some_config_with_settings())
    _zero_some_gate(ld)
    ld.unmasked_K = torch.zeros((2, 1, 1), dtype=torch.float32, requires_grad=True)
    ld.unmasked_C = torch.zeros((2, 1, 1), dtype=torch.float32, requires_grad=True)
    ld.unmasked_b = torch.tensor([[[1.0]], [[3.0]]], dtype=torch.float32, requires_grad=True)

    z, dz = ld.simulate(IC=[[z0, dz0]], t_Grid=[t], params=params, time_domain=[t])[0]

    t_tensor = torch.tensor(t, dtype=z0.dtype).reshape(-1, 1)
    expected_z = z0.reshape(1, 1) + dz0.reshape(1, 1)*t_tensor + t_tensor**2
    expected_dz = dz0.reshape(1, 1) + 2.0*t_tensor
    assert isinstance(z, torch.Tensor)
    assert isinstance(dz, torch.Tensor)
    assert z.dtype == z0.dtype
    assert dz.dtype == dz0.dtype
    assert z.shape == expected_z.shape
    assert dz.shape == expected_dz.shape
    assert torch.allclose(z, expected_z)
    assert torch.allclose(dz, expected_dz)

    # NumPy/CPU inference retains the readable scalar RK4 reference path.
    z_np, dz_np = ld.simulate(
        IC=[[z0.numpy(), dz0.numpy()]], t_Grid=[t], params=params, time_domain=[t]
    )[0]
    numpy.testing.assert_allclose(z_np, expected_z.numpy(), rtol=1.0e-6, atol=1.0e-6)
    numpy.testing.assert_allclose(dz_np, expected_dz.numpy(), rtol=1.0e-6, atol=1.0e-6)


def test_some_and_some_weak_precompute_gate_once_per_tensor_rollout_with_gradients():
    params = numpy.array([[0.25]])
    t = numpy.array([0.0, 0.25, 0.5])

    for model, config in (
        (SOME, _some_config_with_settings(hidden_widths=[1])),
        (SOME_weak, _some_w_config(hidden_widths=[1])),
    ):
        ld = model(n_z=1, Uniform_t_Grid=True, n_p=1, config=config)
        _zero_some_gate(ld)
        ld.unmasked_K = torch.zeros((2, 1, 1), requires_grad=True)
        ld.unmasked_C = torch.zeros((2, 1, 1), requires_grad=True)
        ld.unmasked_b = torch.tensor([[[1.0]], [[3.0]]], requires_grad=True)
        z0 = torch.tensor([1.0], requires_grad=True)
        dz0 = torch.tensor([2.0], requires_grad=True)

        assert ld.w.layers[0].weight.shape[1] == 2  # normalized time and one parameter
        with patch.object(ld.w, "forward", wraps=ld.w.forward) as gate_forward:
            z, dz = ld.simulate(IC=[[z0, dz0]], t_Grid=[t], params=params, time_domain=[t])[0]

        assert gate_forward.call_count == 1
        assert gate_forward.call_args.args[0].shape == (5, 2)  # start/mid/end stage times
        (z.sum() + dz.sum()).backward()
        gate_grad = ld.w.layers[-1].bias.grad
        assert gate_grad is not None and torch.isfinite(gate_grad).all()
        assert torch.count_nonzero(gate_grad) > 0


def test_some_simulate_uses_reference_time_domain_for_gate_normalization():
    params = numpy.array([[0.25]])
    t_window = numpy.array([0.5, 0.75, 1.0])
    t_domain = numpy.array([0.0, 0.5, 1.0])
    z0 = torch.tensor([0.0], dtype=torch.float64)
    dz0 = torch.tensor([0.0], dtype=torch.float64)

    ld = SOME(n_z=1, Uniform_t_Grid=True, n_p=1, config=_some_config_with_settings(hidden_widths=[1]))
    with torch.no_grad():
        first, second = ld.w.layers
        first.weight.zero_()
        first.bias.zero_()
        second.weight.zero_()
        second.bias.zero_()
        first.weight[0, 0] = 1.0
        second.weight[0, 0] = 5.0
        second.weight[1, 0] = -5.0
    ld.unmasked_K = torch.zeros((2, 1, 1), dtype=torch.float32, requires_grad=True)
    ld.unmasked_C = torch.zeros((2, 1, 1), dtype=torch.float32, requires_grad=True)
    ld.unmasked_b = torch.tensor([[[0.0]], [[1.0]]], dtype=torch.float32, requires_grad=True)

    z_global, _ = ld.simulate(IC=[[z0, dz0]], t_Grid=[t_window], params=params, time_domain=[t_domain])[0]
    z_local, _ = ld.simulate(IC=[[z0, dz0]], t_Grid=[t_window], params=params, time_domain=[t_window])[0]

    assert not torch.allclose(z_global, z_local)
    assert z_local[-1, 0] > z_global[-1, 0]


def test_sindy_rhs_matches_affine_model_for_strong_and_weak():
    params = numpy.array([[0.25]])
    t = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)
    z = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.float64)
    coefs = {
        "A": torch.tensor([[1.0, 2.0], [-1.0, 0.5]], dtype=torch.float64),
        "b": torch.tensor([0.25, -0.75], dtype=torch.float64),
    }
    expected = z @ coefs["A"].T + coefs["b"].reshape(1, -1)

    for ld in [
        SINDy(n_z=2, Uniform_t_Grid=True, n_p=1, config=_sindy_config()),
        SINDy_weak(n_z=2, Uniform_t_Grid=True, n_p=1, config=_sindy_w_config()),
    ]:
        ld.set_train_coefs(params[0], {name: value.clone() for name, value in coefs.items()}, torch.device("cpu"))

        rhs = ld.RHS(Z=[[z]], t_Grid=[t], params=params)[0]

        assert isinstance(rhs, torch.Tensor)
        assert rhs.dtype == z.dtype
        assert rhs.device == z.device
        assert torch.allclose(rhs, expected)


def test_damped_spring_rhs_matches_second_order_model_for_strong_and_weak_with_batch_dimension():
    params = numpy.array([[0.25]])
    t = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)
    z = torch.tensor([
        [[1.0, 2.0], [3.0, 4.0]],
        [[5.0, 6.0], [7.0, 8.0]],
        [[9.0, 10.0], [11.0, 12.0]],
    ], dtype=torch.float64)
    dz = 0.5 * z
    coefs = {
        "K": torch.tensor([[1.0, -1.0], [2.0, 0.5]], dtype=torch.float64),
        "C": torch.tensor([[0.25, 0.0], [0.0, -0.5]], dtype=torch.float64),
        "b": torch.tensor([1.0, -2.0], dtype=torch.float64),
    }
    expected = torch.matmul(z, coefs["K"].T) + torch.matmul(dz, coefs["C"].T) + coefs["b"].reshape(1, 1, -1)

    for ld in [
        DampedSpring(n_z=2, Uniform_t_Grid=True, n_p=1, config=_spring_config()),
        DampedSpring_weak(n_z=2, Uniform_t_Grid=True, n_p=1, config=_spring_w_config()),
    ]:
        ld.set_train_coefs(params[0], {name: value.clone() for name, value in coefs.items()}, torch.device("cpu"))

        rhs = ld.RHS(Z=[[z, dz]], t_Grid=[t], params=params)[0]

        assert isinstance(rhs, torch.Tensor)
        assert rhs.shape == z.shape
        assert torch.allclose(rhs, expected)


def test_switch_sindy_rhs_applies_before_after_systems_for_strong_and_weak_numpy_inputs():
    params = numpy.array([[0.25]])
    t = numpy.array([0.0, 0.5, 1.0])
    z = numpy.array([[0.0], [1.0], [2.0]])
    coefs = {
        "A_before": torch.tensor([[1.0]]),
        "b_before": torch.tensor([10.0]),
        "A_after": torch.tensor([[2.0]]),
        "b_after": torch.tensor([20.0]),
    }
    expected = numpy.array([[10.0], [22.0], [24.0]])

    for ld in [
        SwitchSINDy(n_z=1, Uniform_t_Grid=True, n_p=1, switch_time=lambda p: 0.5, config=_switch_config()),
        SwitchSINDy_weak(n_z=1, Uniform_t_Grid=True, n_p=1, switch_time=lambda p: 0.5, config=_switch_w_config()),
    ]:
        ld.set_train_coefs(params[0], {name: value.clone() for name, value in coefs.items()}, torch.device("cpu"))

        rhs = ld.RHS(Z=[[z]], t_Grid=[t], params=params)[0]

        assert isinstance(rhs, numpy.ndarray)
        assert rhs.shape == z.shape
        assert numpy.allclose(rhs, expected)


def test_cable_rhs_matches_uniform_mixture_of_affine_experts():
    params = numpy.array([[0.25]])
    t = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)
    z = torch.tensor([[0.0], [1.0], [2.0]], dtype=torch.float64)

    ld = CABLE(n_z=1, Uniform_t_Grid=True, n_p=1, config=_cable_config())
    _zero_cable_gate(ld)
    ld.unmasked_A = torch.tensor([[[1.0]], [[3.0]]], dtype=torch.float32, requires_grad=True)
    ld.unmasked_b = torch.tensor([[[10.0]], [[20.0]]], dtype=torch.float32, requires_grad=True)

    rhs = ld.RHS(Z=[[z]], t_Grid=[t], params=params)[0]

    expected = 2.0*z + 15.0
    assert isinstance(rhs, torch.Tensor)
    assert rhs.dtype == z.dtype
    assert rhs.shape == z.shape
    assert torch.allclose(rhs, expected)


def test_cable_rhs_omits_bias_when_biases_are_disabled():
    params = numpy.array([[0.25]])
    t = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)
    z = torch.tensor([[0.0], [1.0], [2.0]], dtype=torch.float64)

    ld = CABLE(n_z=1, Uniform_t_Grid=True, n_p=1, config=_cable_config_with_settings(use_biases=False))
    _zero_cable_gate(ld)
    ld.unmasked_A = torch.tensor([[[1.0]], [[3.0]]], dtype=torch.float32, requires_grad=True)

    rhs = ld.RHS(Z=[[z]], t_Grid=[t], params=params)[0]

    expected = 2.0*z
    assert ld.b is None
    assert isinstance(rhs, torch.Tensor)
    assert rhs.dtype == z.dtype
    assert rhs.shape == z.shape
    assert torch.allclose(rhs, expected)


def test_cable_simulate_integrates_constant_uniform_expert_mixture_numpy_inputs():
    params = numpy.array([[0.25]])
    t = numpy.array([0.0, 0.25, 0.5])
    z0 = numpy.array([1.0])

    ld = CABLE(n_z=1, Uniform_t_Grid=True, n_p=1, config=_cable_config())
    _zero_cable_gate(ld)
    ld.unmasked_A = torch.zeros((2, 1, 1), dtype=torch.float32, requires_grad=True)
    ld.unmasked_b = torch.tensor([[[1.0]], [[3.0]]], dtype=torch.float32, requires_grad=True)

    z = ld.simulate(IC=[[z0]], t_Grid=[t], params=params, time_domain=[t])[0][0]

    expected = z0.reshape(1, 1) + 2.0*t.reshape(-1, 1)
    assert isinstance(z, numpy.ndarray)
    assert z.shape == expected.shape
    assert numpy.allclose(z, expected)


def test_cable_simulate_integrates_constant_uniform_expert_mixture_torch_inputs():
    params = numpy.array([[0.25]])
    t = numpy.array([0.0, 0.25, 0.5])
    z0 = torch.tensor([1.0], dtype=torch.float64)

    ld = CABLE(n_z=1, Uniform_t_Grid=True, n_p=1, config=_cable_config())
    _zero_cable_gate(ld)
    ld.unmasked_A = torch.zeros((2, 1, 1), dtype=torch.float32, requires_grad=True)
    ld.unmasked_b = torch.tensor([[[1.0]], [[3.0]]], dtype=torch.float32, requires_grad=True)

    z = ld.simulate(IC=[[z0]], t_Grid=[t], params=params, time_domain=[t])[0][0]

    expected = z0.reshape(1, 1) + 2.0*torch.tensor(t, dtype=z0.dtype).reshape(-1, 1)
    assert isinstance(z, torch.Tensor)
    assert z.dtype == z0.dtype
    assert z.shape == expected.shape
    assert torch.allclose(z, expected)


def test_cable_simulate_uses_reference_time_domain_for_gate_normalization():
    params = numpy.array([[0.25]])
    t_window = numpy.array([0.5, 0.75, 1.0])
    t_domain = numpy.array([0.0, 0.5, 1.0])
    z0 = torch.tensor([0.0], dtype=torch.float64)

    ld = CABLE(n_z=1, Uniform_t_Grid=True, n_p=1, config=_cable_config_with_settings(hidden_widths=[1]))
    with torch.no_grad():
        first, second = ld.w.layers
        first.weight.zero_()
        first.bias.zero_()
        second.weight.zero_()
        second.bias.zero_()
        first.weight[0, 0] = 1.0
        second.weight[0, 0] = 5.0
        second.weight[1, 0] = -5.0
    ld.unmasked_A = torch.zeros((2, 1, 1), dtype=torch.float32, requires_grad=True)
    ld.unmasked_b = torch.tensor([[[0.0]], [[1.0]]], dtype=torch.float32, requires_grad=True)

    z_global = ld.simulate(IC=[[z0]], t_Grid=[t_window], params=params, time_domain=[t_domain])[0][0]
    z_local = ld.simulate(IC=[[z0]], t_Grid=[t_window], params=params, time_domain=[t_window])[0][0]

    assert not torch.allclose(z_global, z_local)
    assert z_local[-1, 0] > z_global[-1, 0]


def test_cable_compute_losses_updates_and_applies_hard_coefficient_masks():
    params = numpy.array([[0.25]])
    t = torch.linspace(0.0, 1.0, 5)
    z = torch.zeros((5, 1))

    ld = CABLE(
        n_z=1,
        Uniform_t_Grid=True,
        n_p=1,
        config=_cable_config_with_settings(
            use_mask=True,
            mask_threshold=0.5,
            first_mask_step=2,
            mask_update_freq=3,
        ),
    )
    _zero_cable_gate(ld)
    ld.unmasked_A = torch.tensor([[[0.25]], [[2.0]]], dtype=torch.float32, requires_grad=True)
    ld.unmasked_b = torch.tensor([[[0.25]], [[3.0]]], dtype=torch.float32, requires_grad=True)

    ld.compute_losses(Latent_States=[[z]], t_Grid=[t], step_in_round=1, params=params)

    assert torch.allclose(ld.A_mask, torch.ones_like(ld.A_mask))
    assert torch.allclose(ld.b_mask, torch.ones_like(ld.b_mask))

    ld.compute_losses(Latent_States=[[z]], t_Grid=[t], step_in_round=2, params=params)

    assert torch.allclose(ld.A_mask, torch.tensor([[[0.0]], [[1.0]]]))
    assert torch.allclose(ld.b_mask, torch.tensor([[[0.0]], [[1.0]]]))
    assert torch.allclose(ld.A.detach(), torch.tensor([[[0.0]], [[2.0]]]))
    assert torch.allclose(ld.b.detach(), torch.tensor([[[0.0]], [[3.0]]]))


@pytest.mark.parametrize("ld_type", [CABLE, CABLE_weak, SOME, SOME_weak])
def test_coefficient_mask_schedule_restarts_each_round_and_retains_masks(
    ld_type: type[CABLE] | type[SOME],
) -> None:
    """Prune only at round-local thresholds without restoring previously removed entries."""
    settings: dict[str, bool | float | int] = {
        "use_mask": True, "mask_threshold": 0.5,
        "first_mask_step": 2, "mask_update_freq": 2,
    }
    if ld_type is CABLE:
        ld: CABLE | SOME = ld_type(
            n_z=1, Uniform_t_Grid=True, n_p=1,
            config=_cable_config_with_settings(**settings),
        )
    elif ld_type is CABLE_weak:
        config_dict: dict = _cable_w_config().model_dump()
        config_dict["cable"].update(settings)
        ld = ld_type(n_z=1, Uniform_t_Grid=True, n_p=1,
                     config=WeakCABLELatentDynamicsConfig.model_validate(config_dict))
    elif ld_type is SOME:
        ld = ld_type(n_z=1, Uniform_t_Grid=True, n_p=1,
                     config=_some_config_with_settings(**settings))
    else:
        ld = ld_type(n_z=1, Uniform_t_Grid=True, n_p=1,
                     config=_some_w_config(**settings))

    params: numpy.ndarray = numpy.array([[0.25]])
    t: torch.Tensor = torch.linspace(0.0, 1.0, 9)
    latent_states: list[list[torch.Tensor]] = [[torch.zeros((9, 1)) for _ in range(ld.n_IC)]]
    if isinstance(ld, (CABLE_weak, SOME_weak)):
        ld.add_weight_functions(params[0], t)
    coefficient_names: tuple[str, ...] = (
        ("unmasked_A", "unmasked_b") if isinstance(ld, CABLE)
        else ("unmasked_K", "unmasked_C", "unmasked_b")
    )
    mask_names: tuple[str, ...] = (
        ("A_mask", "b_mask") if isinstance(ld, CABLE) else ("K_mask", "C_mask", "b_mask")
    )
    with torch.no_grad():
        for name in coefficient_names:
            coefficient: torch.Tensor = getattr(ld, name)
            coefficient.fill_(1.0)
            coefficient.flatten()[0] = 0.25

    with patch.object(ld, "_update_mask", wraps=ld._update_mask) as update_mask:
        for round_index in range(2):
            if round_index == 1:
                # Make a surviving entry small and a removed entry large before the next round.
                with torch.no_grad():
                    for name in coefficient_names:
                        coefficient = getattr(ld, name)
                        coefficient.flatten()[0] = 2.0
                        coefficient.flatten()[-1] = 0.25
            previous_masks: list[torch.Tensor] = [getattr(ld, name).clone() for name in mask_names]

            for step_in_round in range(6):
                ld.compute_losses(Latent_States=latent_states, t_Grid=[t],
                                  step_in_round=step_in_round, params=params)
                expected_updates: int = (0 if step_in_round < 2 else 1 + (step_in_round - 2) // 2)
                assert update_mask.call_count == 2 * round_index + expected_updates
                for name, previous_mask in zip(mask_names, previous_masks):
                    mask: torch.Tensor = getattr(ld, name)
                    if step_in_round < 2:
                        torch.testing.assert_close(mask, previous_mask, rtol=0.0, atol=0.0)
                    else:
                        assert mask.flatten()[0].item() == 0.0
                        assert mask.flatten()[-1].item() == (1.0 if round_index == 0 else 0.0)


@pytest.mark.parametrize(
    "ld_type",
    [LatentDynamics, CABLE, CABLE_weak, SOME, SOME_weak, SINDy, SINDy_weak,
     SwitchSINDy, SwitchSINDy_weak, DampedSpring, DampedSpring_weak],
)
def test_compute_losses_documents_required_round_local_step(ld_type: type[LatentDynamics]) -> None:
    """Expose the same required counter argument in the base and all concrete models."""
    parameters: dict = inspect.signature(ld_type.compute_losses).parameters
    assert "step" not in parameters
    assert parameters["step_in_round"].default is inspect.Parameter.empty
    assert "step_in_round : int" in ld_type.compute_losses.__doc__
    assert "at zero in each round" in ld_type.compute_losses.__doc__


def test_cable_export_load_restores_unmasked_coefficients_and_masks():
    ld = CABLE(
        n_z=1,
        Uniform_t_Grid=True,
        n_p=1,
        config=_cable_config_with_settings(
            use_mask=True,
            mask_threshold=0.5,
            first_mask_step=1,
            mask_update_freq=1,
        ),
    )
    ld.unmasked_A = torch.tensor([[[0.0]], [[2.0]]], dtype=torch.float32, requires_grad=True)
    ld.unmasked_b = torch.tensor([[[0.0]], [[3.0]]], dtype=torch.float32, requires_grad=True)
    ld.A_mask = torch.tensor([[[0.0]], [[1.0]]], dtype=torch.float32)
    ld.b_mask = torch.tensor([[[0.0]], [[1.0]]], dtype=torch.float32)

    exported = ld.export()

    ld2 = CABLE(
        n_z=1,
        Uniform_t_Grid=True,
        n_p=1,
        config=_cable_config_with_settings(
            use_mask=True,
            mask_threshold=0.5,
            first_mask_step=1,
            mask_update_freq=1,
        ),
    )
    ld2.load(exported)

    assert torch.allclose(ld2.unmasked_A, ld.unmasked_A)
    assert torch.allclose(ld2.unmasked_b, ld.unmasked_b)
    assert torch.allclose(ld2.A_mask, ld.A_mask)
    assert torch.allclose(ld2.b_mask, ld.b_mask)
    assert torch.allclose(ld2.A, torch.tensor([[[0.0]], [[2.0]]]))
    assert torch.allclose(ld2.b, torch.tensor([[[0.0]], [[3.0]]]))
    assert ld2.unmasked_A.requires_grad and ld2.unmasked_A.is_leaf
    assert ld2.unmasked_b.requires_grad and ld2.unmasked_b.is_leaf


def test_some_export_load_restores_unequal_expert_pools_and_masks():
    config = _some_config_with_settings(
        n_experts_D=2,
        n_experts_V=3,
        n_active_D=1,
        n_active_V=2,
        use_mask=True,
        mask_threshold=0.5,
        first_mask_step=1,
        mask_update_freq=1,
    )
    ld = SOME(n_z=1, Uniform_t_Grid=True, n_p=1, config=config)
    ld.unmasked_K = torch.tensor([[[1.0]], [[2.0]]], dtype=torch.float32, requires_grad=True)
    ld.unmasked_C = torch.tensor([[[3.0]], [[4.0]], [[5.0]]], dtype=torch.float32, requires_grad=True)
    ld.unmasked_b = torch.tensor([[[6.0]], [[7.0]]], dtype=torch.float32, requires_grad=True)
    ld.K_mask = torch.tensor([[[0.0]], [[1.0]]])
    ld.C_mask = torch.tensor([[[1.0]], [[0.0]], [[1.0]]])
    ld.b_mask = torch.tensor([[[1.0]], [[0.0]]])
    with torch.no_grad():
        ld.w.layers[-1].bias.copy_(torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]))

    exported = ld.export()
    ld2 = SOME(n_z=1, Uniform_t_Grid=True, n_p=1, config=config)
    ld2.load(exported)

    assert ld2.unmasked_K.shape == (2, 1, 1)
    assert ld2.unmasked_C.shape == (3, 1, 1)
    assert torch.allclose(ld2.unmasked_K, ld.unmasked_K)
    assert torch.allclose(ld2.unmasked_C, ld.unmasked_C)
    assert torch.allclose(ld2.unmasked_b, ld.unmasked_b)
    assert torch.allclose(ld2.K_mask, ld.K_mask)
    assert torch.allclose(ld2.C_mask, ld.C_mask)
    assert torch.allclose(ld2.b_mask, ld.b_mask)
    assert torch.allclose(ld2.K, torch.tensor([[[0.0]], [[2.0]]]))
    assert torch.allclose(ld2.C, torch.tensor([[[3.0]], [[0.0]], [[5.0]]]))
    assert torch.allclose(ld2.b, torch.tensor([[[6.0]], [[0.0]]]))
    assert torch.allclose(ld2.w.layers[-1].bias, ld.w.layers[-1].bias)
    assert ld2.unmasked_K.requires_grad and ld2.unmasked_K.is_leaf
    assert ld2.unmasked_C.requires_grad and ld2.unmasked_C.is_leaf
    assert ld2.unmasked_b.requires_grad and ld2.unmasked_b.is_leaf


def test_cable_compute_losses_uses_dense_pre_topk_weights_for_diversity_and_tail_diagnostic():
    params = numpy.array([[0.25]])
    t = torch.linspace(0.0, 1.0, 5)
    z = torch.zeros((5, 1))

    ld = CABLE(n_z=1, Uniform_t_Grid=True, n_p=1, config=_cable_config(n_active=1))
    _zero_cable_gate(ld)
    ld.unmasked_A = torch.zeros((2, 1, 1), dtype=torch.float32, requires_grad=True)
    ld.unmasked_b = torch.zeros((2, 1, 1), dtype=torch.float32, requires_grad=True)

    result = ld.compute_losses(
        Latent_States=[[z]],
        t_Grid=[t],
        step_in_round=0,
        params=params,
    )
    losses = result.losses

    assert set(losses.keys()) == {"LD", "coef", "diversity", "tail"}
    assert torch.allclose(losses["LD"], torch.tensor(0.0))
    assert torch.allclose(losses["coef"], torch.tensor(0.0))
    # The dense weights are [0.5, 0.5] at every time, so the global CV diversity loss is zero.
    assert torch.allclose(losses["diversity"], torch.tensor(0.0))
    # With two uniform dense weights and n_active = 1, the mass outside the largest active-weight
    # set is 0.5 at every sample.
    # The tail-mass penalty is therefore mean(0.5**2) = 0.25.
    assert torch.allclose(losses["tail"], torch.tensor(0.25))
    assert torch.allclose(result.metrics["loss/tail/total"], torch.tensor(0.25))
    assert torch.allclose(result.metrics["expert/num_engaged/mean"], torch.tensor(2.0))
    assert torch.allclose(result.metrics["expert/num_engaged/std"], torch.tensor(0.0))
    assert torch.allclose(result.metrics["expert/num_engaged/min"], torch.tensor(2.0))
    assert torch.allclose(result.metrics["expert/num_engaged/max"], torch.tensor(2.0))
    assert torch.allclose(result.metrics["expert/times_engaged/mean"], torch.tensor(5.0))
    assert torch.allclose(result.metrics["expert/times_engaged/std"], torch.tensor(0.0))
    assert torch.allclose(result.metrics["expert/times_engaged/min"], torch.tensor(5.0))
    assert torch.allclose(result.metrics["expert/times_engaged/max"], torch.tensor(5.0))
    assert torch.allclose(result.metrics["expert/num_ever_engaged"], torch.tensor(2.0))
    assert _loss_metric_keys(result.metrics) == {
        "loss/LD/total",
        "loss/coef/A",
        "loss/coef/b",
        "loss/coef/total",
        "loss/diversity/total",
        "loss/tail/total",
    }
    assert torch.allclose(ld.last_tail_mass_loss, torch.tensor(0.25))
    assert len(ld.last_tail_mass_loss_list) == 1
    assert torch.allclose(ld.last_tail_mass_loss_list[0], torch.tensor(0.25))


def test_non_cable_latent_dynamics_log_loss_totals_only():
    params = numpy.array([[0.25], [0.75]])
    t = torch.linspace(0.0, 1.0, 5)
    z = torch.zeros((5, 1))

    ld = SINDy(n_z=1, Uniform_t_Grid=True, n_p=1, config=_sindy_config())
    for param in params:
        ld.set_train_coefs(
            param,
            {"A": torch.zeros((1, 1)), "b": torch.zeros(1)},
            torch.device("cpu"),
        )

    result = ld.compute_losses(
        Latent_States=[[z], [z]],
        t_Grid=[t, t],
        step_in_round=0,
        params=params,
    )

    assert _loss_metric_keys(result.metrics) == {
        "loss/LD/total",
        "loss/coef/total",
        "loss/stab/total",
    }
    _assert_loss_metrics_have_total_suffix(result.metrics)


def test_cable_global_losses_are_not_divided_by_number_of_parameters():
    params = numpy.array([[0.25], [0.75]])
    t = torch.linspace(0.0, 1.0, 5)
    z = torch.zeros((5, 1))

    ld = CABLE(n_z=1, Uniform_t_Grid=True, n_p=1, config=_cable_config(n_active=2))
    _zero_cable_gate(ld)
    ld.unmasked_A = torch.tensor([[[1.0]], [[3.0]]], dtype=torch.float32, requires_grad=True)
    ld.unmasked_b = torch.zeros((2, 1, 1), dtype=torch.float32, requires_grad=True)

    losses = ld.compute_losses(
        Latent_States=[[z], [z]],
        t_Grid=[t, t],
        step_in_round=0,
        params=params,
    ).losses

    assert torch.allclose(losses["coef"], torch.tensor(4.0))
    assert torch.allclose(losses["diversity"], torch.tensor(0.0))


def test_cable_weak_compute_losses_returns_scalar_totals_and_metrics():
    params = numpy.array([[0.25]])
    t = torch.linspace(0.0, 1.0, 9)
    z = torch.zeros((9, 1))

    ld = CABLE_weak(n_z=1, Uniform_t_Grid=True, n_p=1, config=_cable_w_config(n_active=1))
    _zero_cable_gate(ld)
    ld.unmasked_A = torch.zeros((2, 1, 1), dtype=torch.float32, requires_grad=True)
    ld.unmasked_b = torch.zeros((2, 1, 1), dtype=torch.float32, requires_grad=True)
    ld.add_weight_functions(params[0], t)

    result = ld.compute_losses(
        Latent_States=[[z]],
        t_Grid=[t],
        step_in_round=0,
        params=params,
    )

    assert set(result.losses.keys()) == {"LD", "coef", "diversity", "tail"}
    assert all(loss.ndim == 0 for loss in result.losses.values())
    assert torch.allclose(result.losses["LD"], torch.tensor(0.0))
    assert torch.allclose(result.metrics["loss/LD/total"], torch.tensor(0.0))
    assert torch.allclose(result.metrics["expert/num_engaged/mean"], torch.tensor(2.0))
    assert torch.allclose(result.metrics["expert/num_engaged/std"], torch.tensor(0.0))
    assert torch.allclose(result.metrics["expert/num_engaged/min"], torch.tensor(2.0))
    assert torch.allclose(result.metrics["expert/num_engaged/max"], torch.tensor(2.0))
    assert torch.allclose(result.metrics["expert/times_engaged/mean"], torch.tensor(9.0))
    assert torch.allclose(result.metrics["expert/times_engaged/std"], torch.tensor(0.0))
    assert torch.allclose(result.metrics["expert/times_engaged/min"], torch.tensor(9.0))
    assert torch.allclose(result.metrics["expert/times_engaged/max"], torch.tensor(9.0))
    assert torch.allclose(result.metrics["expert/num_ever_engaged"], torch.tensor(2.0))
    assert _loss_metric_keys(result.metrics) == {
        "loss/LD/total",
        "loss/coef/A",
        "loss/coef/b",
        "loss/coef/total",
        "loss/diversity/total",
        "loss/tail/total",
    }


def test_some_weak_compute_losses_returns_scalar_totals_and_separate_weak_metrics():
    params = numpy.array([[0.25]])
    t = torch.linspace(0.0, 1.0, 9)
    z = torch.zeros((9, 1))
    dz = t.reshape(-1, 1)

    ld = SOME_weak(
        n_z=1,
        Uniform_t_Grid=True,
        n_p=1,
        config=_some_w_config(
            n_experts_V=3,
            n_active_D=2,
            n_active_V=1,
        ),
    )
    _zero_some_gate(ld)
    ld.unmasked_K = torch.zeros((2, 1, 1), dtype=torch.float32, requires_grad=True)
    ld.unmasked_C = torch.zeros((3, 1, 1), dtype=torch.float32, requires_grad=True)
    ld.unmasked_b = torch.zeros((2, 1, 1), dtype=torch.float32, requires_grad=True)
    ld.add_weight_functions(params[0], t)

    result = ld.compute_losses(
        Latent_States=[[z, dz]],
        t_Grid=[t],
        step_in_round=0,
        params=params,
    )

    assert set(result.losses.keys()) == {
        "LD", "coef", "diversity/D", "diversity/V", "tail/D", "tail/V",
    }
    assert all(loss.ndim == 0 for loss in result.losses.values())
    assert torch.allclose(result.metrics["weak/weight_fun_residuals_D/mean"], torch.tensor(0.0))
    assert result.metrics["weak/weight_fun_residuals_V/mean"] > 0.0
    assert torch.allclose(result.losses["tail/D"], torch.tensor(0.0))
    assert torch.allclose(result.losses["tail/V"], torch.tensor(4.0/9.0))
    assert _loss_metric_keys(result.metrics) == {
        "loss/LD/total",
        "loss/coef/K",
        "loss/coef/C",
        "loss/coef/b",
        "loss/coef/total",
        "loss/diversity/D",
        "loss/diversity/V",
        "loss/tail/D",
        "loss/tail/V",
    }
