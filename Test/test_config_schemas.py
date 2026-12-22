import copy
import os
import sys
from pathlib import Path

import pytest
import yaml
from pydantic import TypeAdapter, ValidationError

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.append(SRC)

from HLaSDI.Schemas import ExperimentConfig, LatentDynamicsConfig, WeakSOMELatentDynamicsConfig, validate_experiment_config


CONFIGURATION_DIR: Path = Path(__file__).resolve().parent.parent / "configuration"


def _load_example(name: str) -> dict:
    with open(CONFIGURATION_DIR / name, "r") as f:
        return yaml.safe_load(f)


def test_all_configs_validate() -> None:
    """Validate every shipped YAML file and reject a missing configuration directory."""

    paths: list[Path] = sorted(CONFIGURATION_DIR.glob("*.yml"))
    assert paths, f"No YAML configurations found in {CONFIGURATION_DIR}"
    for path in paths:
        with open(path, "r") as f:
            validated = validate_experiment_config(yaml.safe_load(f))
        assert validated.trainer.type
        assert validated.latent_dynamics.type
        assert validated.physics.type
        if validated.latent_dynamics.type in {"spring", "spring_w", "some", "some_w"}:
            assert validated.latent_dynamics.rk4_affine_block_size == 8
        assert validated.precision.cuda_matmul_allow_tf32 is False
        assert validated.precision.cudnn_allow_tf32 is False


@pytest.mark.parametrize("ld_type", ["spring", "spring_w", "some", "some_w"])
@pytest.mark.parametrize("block_size", [None, 0, -1, 2.5, 3, 8])
def test_schema_requires_positive_rk4_affine_block_size(ld_type: str, block_size: int | float | None) -> None:
    """Require an explicit positive block size for each batched affine RK4 model."""
    example: str = {"spring": "Burgers.yml", "spring_w": "Burgers_weak.yml"}.get(ld_type, "WaveEquation.yml")
    config: dict = _load_example(example)["latent_dynamics"]
    config["type"] = ld_type
    if ld_type == "some_w":
        config["weak"] = {"test_func_type": "PC-poly", "test_func_width": 0.5, "overlap": 0.5}
    if block_size is None:
        config.pop("rk4_affine_block_size", None)
    else:
        config["rk4_affine_block_size"] = block_size

    adapter: TypeAdapter = TypeAdapter(LatentDynamicsConfig)
    if block_size is None or block_size <= 0 or block_size == 2.5:
        with pytest.raises(ValidationError, match="rk4_affine_block_size"):
            adapter.validate_python(config)
    else:
        validated = adapter.validate_python(config)
        assert validated.rk4_affine_block_size == block_size
        assert adapter.validate_python(validated.model_dump()).rk4_affine_block_size == block_size


@pytest.mark.parametrize("field", ["precision", "cuda_matmul_allow_tf32", "cudnn_allow_tf32"])
def test_schema_requires_explicit_precision(field: str) -> None:
    """Require the section and both flags rather than using backend defaults."""

    config: dict = _load_example("Explicit.yml")
    if field == "precision":
        del config[field]
    else:
        del config["precision"][field]
    with pytest.raises(ValidationError, match="Field required"):
        validate_experiment_config(config)


def test_precision_round_trip_preserves_both_controls() -> None:
    """Saved experiment configs retain precision choices for restart and analysis."""

    config: dict = _load_example("Explicit.yml")
    config["precision"] = {"cuda_matmul_allow_tf32": True, "cudnn_allow_tf32": False}
    validated: ExperimentConfig = validate_experiment_config(config)
    saved: dict = validated.to_runtime_dict()

    assert saved["precision"] == config["precision"]
    assert validate_experiment_config(saved).precision == validated.precision


def test_schema_rejects_misspelled_precision_control() -> None:
    """Reject misspelled TF32 controls rather than silently ignoring them."""

    config: dict = _load_example("Explicit.yml")
    config["precision"]["cudnn_allow_tf3"] = False
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        validate_experiment_config(config)


def test_telegraphers_profile_config_captures_mature_rollout_in_short_run():
    config = validate_experiment_config(_load_example("Telegraphers_Profile.yml"))
    rollout = config.trainer.Second_Order_Rollout

    assert config.trainer.max_iter == 4
    assert config.trainer.n_iter == 4
    assert config.trainer.profiler_epoch == 2
    assert rollout.p_rollout_init == rollout.max_p_rollout == 0.5


@pytest.mark.parametrize("profiler_epoch", [0, -1, 5])
def test_schema_rejects_invalid_profiler_epoch(profiler_epoch: int):
    config = _load_example("Telegraphers_Profile.yml")
    config["trainer"]["profiler_epoch"] = profiler_epoch

    with pytest.raises(ValidationError, match="profiler_epoch|greater than or equal to 1"):
        validate_experiment_config(config)


def test_schema_requires_explicit_profiler_epoch():
    config = _load_example("Burgers2D.yml")
    del config["trainer"]["profiler_epoch"]

    with pytest.raises(ValidationError, match="Field required"):
        validate_experiment_config(config)


def test_schema_rejects_unknown_keys():
    config = _load_example("Burgers2D.yml")
    config["trainer"]["typo_learning_rate"] = 1.0

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        validate_experiment_config(config)


def test_some_schema_rejects_removed_state_gate_option():
    config = _load_example("Telegraphers.yml")
    config["latent_dynamics"]["some"]["use_z_in_gate"] = False

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        validate_experiment_config(config)

    weak_config = copy.deepcopy(config["latent_dynamics"])
    weak_config["type"] = "some_w"
    weak_config["weak"] = {
        "test_func_type": "PC-poly",
        "test_func_width": 0.5,
        "overlap": 0.5,
    }
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        WeakSOMELatentDynamicsConfig.model_validate(weak_config)


def test_schema_rejects_nonpositive_learning_rate():
    config = _load_example("Burgers2D.yml")
    config["trainer"]["First_Order_Rollout"]["lr"] = 0.0

    with pytest.raises(ValidationError, match="greater than 0"):
        validate_experiment_config(config)


def test_schema_rejects_missing_explicit_noise_ratio():
    config = _load_example("Burgers2D.yml")
    del config["trainer"]["noise_ratio"]

    with pytest.raises(ValidationError, match="Field required"):
        validate_experiment_config(config)


def test_schema_rejects_missing_interpolator_config():
    config = _load_example("Burgers2D.yml")
    del config["latent_dynamics"]["interpolator"]

    with pytest.raises(ValidationError, match="Field required"):
        validate_experiment_config(config)


def test_schema_accepts_rbf_interpolator_kernel():
    config = _load_example("Burgers2D.yml")
    kernel = config["latent_dynamics"]["interpolator"]["GP"]["kernel"]
    kernel["type"] = "RBF"
    del kernel["nu"]

    validated = validate_experiment_config(config)

    assert validated.latent_dynamics.interpolator.GP.kernel.type == "RBF"


def test_schema_rejects_incompatible_trainer_and_latent_dynamics_order():
    config = _load_example("Burgers2D.yml")
    config["trainer"]["type"] = "Second_Order_Rollout"
    config["trainer"]["Second_Order_Rollout"] = copy.deepcopy(
        config["trainer"].pop("First_Order_Rollout")
    )
    config["trainer"]["Second_Order_Rollout"]["loss_weights"]["chain_rule"] = 1.0
    config["trainer"]["Second_Order_Rollout"]["loss_weights"]["consistency"] = 1.0
    config["trainer"]["Second_Order_Rollout"]["loss_types"]["chain_rule"] = "MSE"
    config["trainer"]["Second_Order_Rollout"]["loss_types"]["consistency"] = "MSE"

    with pytest.raises(ValidationError, match="requires n_IC=2"):
        validate_experiment_config(config)
