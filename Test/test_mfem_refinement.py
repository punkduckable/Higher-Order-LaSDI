"""Check explicit refinement schemas and wrapper calls without importing MFEM."""

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import numpy
import pytest
import yaml
from pydantic import ValidationError

PROJECT_DIR: Path = Path(__file__).resolve().parents[1]
sys.path.append(os.fspath(PROJECT_DIR / "src"))

from HLaSDI.Physics.Physics import Physics
from HLaSDI.Schemas import (
    AdvectionPhysicsConfig,
    BasePhysicsConfig,
    KleinGordonPhysicsConfig,
    NonlinearElasticityPhysicsConfig,
    TelegraphersPhysicsConfig,
    WaveEquationPhysicsConfig,
)


MFEM_MODELS: list[tuple[str, str, type[BasePhysicsConfig], dict[str, int]]] = [
    ("Advection", "advection", AdvectionPhysicsConfig, {"ser_ref_levels": 2, "par_ref_levels": 1}),
    ("KleinGordon", "klein_gordon", KleinGordonPhysicsConfig, {"ref_levels": 3}),
    ("NonlinearElasticity", "nonlinear_elasticity", NonlinearElasticityPhysicsConfig,
     {"ser_ref_levels": 2, "par_ref_levels": 0}),
    ("Telegraphers", "telegraphers", TelegraphersPhysicsConfig, {"ref_levels": 4}),
    ("WaveEquation", "wave_equation", WaveEquationPhysicsConfig, {"ref_levels": 2}),
]


def load_example(kind: str) -> dict:
    """Read the shipped experiment for one physics model."""
    path: Path = PROJECT_DIR / "configuration" / f"{kind}.yml"
    return yaml.safe_load(path.read_text())


@pytest.mark.parametrize("kind, solver_name, schema, refinement", MFEM_MODELS)
def test_mfem_examples_set_explicit_refinement(
    kind: str, solver_name: str, schema: type[BasePhysicsConfig], refinement: dict[str, int],
) -> None:
    """Keep the shipped refinement counts explicit and preserve other model resolutions."""
    config: BasePhysicsConfig = schema.model_validate(load_example(kind)["physics"])
    settings = getattr(config, kind)
    for field, value in refinement.items():
        assert getattr(settings, field) == value
        assert type(settings).model_fields[field].is_required()


@pytest.mark.parametrize("kind, solver_name, schema, refinement", MFEM_MODELS)
def test_mfem_schemas_require_each_refinement_count(
    kind: str, solver_name: str, schema: type[BasePhysicsConfig], refinement: dict[str, int],
) -> None:
    """Reject omitted refinement counts instead of using solver defaults."""
    for field in refinement:
        config: dict = load_example(kind)["physics"]
        del config[kind][field]
        with pytest.raises(ValidationError, match=field):
            schema.model_validate(config)


@pytest.mark.parametrize("kind, solver_name, schema, refinement", MFEM_MODELS)
@pytest.mark.parametrize("value", [-1, 1.5])
def test_mfem_schemas_reject_invalid_refinement_counts(
    kind: str, solver_name: str, schema: type[BasePhysicsConfig], refinement: dict[str, int],
    value: float,
) -> None:
    """Require nonnegative integer refinement counts."""
    for field in refinement:
        config: dict = load_example(kind)["physics"]
        config[kind][field] = value
        with pytest.raises(ValidationError, match=field):
            schema.model_validate(config)


@pytest.mark.parametrize("kind, solver_name, schema, refinement", MFEM_MODELS)
def test_mfem_schemas_allow_zero_refinement(
    kind: str, solver_name: str, schema: type[BasePhysicsConfig], refinement: dict[str, int],
) -> None:
    """Allow each refinement stage to be skipped explicitly."""
    config: dict = load_example(kind)["physics"]
    config[kind].update({field: 0 for field in refinement})
    settings = getattr(schema.model_validate(config), kind)
    assert all(getattr(settings, field) == 0 for field in refinement)


@pytest.mark.parametrize("kind, solver_name, schema, refinement", MFEM_MODELS)
@pytest.mark.parametrize("value", [0, 4])
def test_mfem_wrappers_forward_refinement_to_initialization_and_solve(
    kind: str, solver_name: str, schema: type[BasePhysicsConfig], refinement: dict[str, int],
    value: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use the configured resolution in both solver calls and keep output shapes unchanged."""
    def simulate(**kwargs: object) -> tuple[numpy.ndarray, ...]:
        """Return small deterministic arrays in the selected solver's output format."""
        times = kwargs["t_Grid"]
        assert isinstance(times, numpy.ndarray)
        positions: numpy.ndarray = numpy.array([[0.0, 0.1, 0.2], [0.0, 0.2, 0.1]])
        components: int = 2 if kind == "NonlinearElasticity" else 1
        displacement: numpy.ndarray = numpy.zeros((times.size, components, positions.shape[1]))
        if kind == "Advection":
            return displacement, positions, times, positions.min(axis=1), positions.max(axis=1)
        return displacement, numpy.zeros_like(displacement), positions, times

    simulator: Mock = Mock(side_effect=simulate)
    solver_stub: ModuleType = ModuleType(f"HLaSDI.Physics.PyMFEM.{solver_name}")
    solver_stub.Simulate = simulator
    solver_stub.Initial_Displacement = object
    solver_stub.Initial_Velocity = object
    monkeypatch.setitem(sys.modules, solver_stub.__name__, solver_stub)

    # Load a separate wrapper module so the stub cannot remain in the normal import cache.
    spec = importlib.util.spec_from_file_location(
        f"_mfem_refinement_{kind}", PROJECT_DIR / "src" / "HLaSDI" / "Physics" / f"{kind}.py",
    )
    assert spec is not None and spec.loader is not None
    module: ModuleType = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    experiment: dict = load_example(kind)
    config_dict: dict = experiment["physics"]
    config_dict[kind].update({field: value for field in refinement})
    config_dict[kind].update({"n_t": 3, "t_max": 0.02})
    config: BasePhysicsConfig = schema.model_validate(config_dict)
    param_names: list[str] = [parameter["name"] for parameter in experiment["parameter_space"]["parameters"]]
    physics: Physics = getattr(module, kind)(config, param_names)
    states, times = physics.solve(numpy.ones(len(param_names)))

    assert simulator.call_count == 2
    for call in simulator.call_args_list:
        assert {field: call.kwargs[field] for field in refinement} == {field: value for field in refinement}
    assert len(states) == physics.n_IC
    assert all(tuple(state.shape) == (3, *physics.Frame_Shape) for state in states)
    assert tuple(times.shape) == (3,)
    numpy.testing.assert_array_equal(simulator.call_args.kwargs["Positions"], physics.X_Positions)


def test_telegraphers_profile_uses_the_extra_refinement_round() -> None:
    """Use the same refined mesh in the short profiling configuration."""
    path: Path = PROJECT_DIR / "configuration" / "Telegraphers_Profile.yml"
    config = TelegraphersPhysicsConfig.model_validate(yaml.safe_load(path.read_text())["physics"])
    assert config.Telegraphers.ref_levels == 4
