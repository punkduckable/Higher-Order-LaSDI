"""Check output paths for training, loading, analysis, and batch jobs."""

import importlib
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy
import pytest
import torch

PROJECT_DIR: Path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))
sys.path.insert(0, str(PROJECT_DIR))

from HLaSDI.Schemas import BaseTrainerConfig
from HLaSDI.Trainer.Trainer import Trainer
from scripts.utilities.jsonl_to_tensorboard import default_logdir
from scripts.training.run_experiment import Save
from scripts.training import run_experiment

trainer_module = importlib.import_module("HLaSDI.Trainer.Trainer")
animate_module = importlib.import_module("HLaSDI.Plotting.Animate")
analyze_module = importlib.import_module("scripts.evaluation.analyze_experiment")


@pytest.fixture
def trainer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Trainer:
    """Build a CPU trainer whose project directory is a temporary directory."""

    monkeypatch.setattr(trainer_module, "__file__", str(tmp_path / "src/HLaSDI/Trainer/Trainer.py"))
    config: BaseTrainerConfig = BaseTrainerConfig(
        type="test", max_iter=1, n_iter=1, max_greedy_iter=1,
        normalize=False, device="cpu", noise_ratio=0.0, profiler_epoch=None,
    )
    physics = SimpleNamespace(n_IC=1, config=SimpleNamespace(type="Burgers"))
    model = SimpleNamespace(n_IC=1)
    return Trainer(1, physics, model, model, SimpleNamespace(), config, run_ID="test_run")


def test_run_directories_are_centralized(trainer: Trainer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Output paths must not depend on the current working directory."""

    monkeypatch.chdir(tmp_path / "Outputs")
    trainer._Set_Run_Directories()
    run_dir: Path = tmp_path / "Outputs/test_run"

    assert Path(trainer.results_dir) == run_dir
    assert Path(trainer.figures_dir) == run_dir / "Figures"
    assert Path(trainer.checkpoint_dir) == run_dir / "checkpoint"
    assert Path(trainer.checkpoint_file) == run_dir / "checkpoint/checkpoint.pt"
    assert trainer.checkpoint_path == trainer.checkpoint_file
    assert Path(trainer.metrics_path) == run_dir / "Burgers_metrics.jsonl"
    assert (run_dir / "Figures").is_dir()
    assert (run_dir / "checkpoint").is_dir()
    assert not (tmp_path / "results").exists()
    assert not (tmp_path / "Figures").exists()
    assert not (tmp_path / "checkpoint").exists()


def test_generated_run_id_keeps_existing_format(trainer: Trainer, monkeypatch: pytest.MonkeyPatch) -> None:
    """New runs retain the physics, time, and PID naming scheme."""

    monkeypatch.setattr(trainer_module.time, "strftime", lambda *args: "12_07_14_30_00")
    monkeypatch.setattr(trainer_module.os, "getpid", lambda: 1234)
    new_trainer: Trainer = Trainer(
        1, trainer.physics, trainer.encoder_decoder, trainer.latent_dynamics,
        trainer.param_space, trainer.config,
    )

    assert new_trainer.run_ID == "Burgers_12_07_14_30_00_1234"
    assert Path(new_trainer.results_dir).parent.name == "Outputs"


@pytest.mark.parametrize("run_ID", [None, "restarted_run"])
def test_load_rebuilds_output_paths(trainer: Trainer, tmp_path: Path, run_ID: str | None) -> None:
    """Loading uses the run ID, not the old serialized directory paths."""

    trainer.U_Test = [[torch.zeros(1)]]
    state: dict = trainer.export()
    state.update(
        run_ID="saved_run", results_dir="old/results/saved_run",
        figures_dir="old/Figures/saved_run", checkpoint_dir="old/checkpoint/saved_run",
        checkpoint_file="old/checkpoint/saved_run/checkpoint.pt",
    )
    trainer.load(state, run_ID=run_ID)
    expected_ID: str = "saved_run" if run_ID is None else run_ID
    run_dir: Path = tmp_path / "Outputs" / expected_ID

    assert trainer.run_ID == expected_ID
    assert Path(trainer.results_dir) == run_dir
    assert Path(trainer.figures_dir) == run_dir / "Figures"
    assert Path(trainer.checkpoint_file) == run_dir / "checkpoint/checkpoint.pt"
    assert Path(trainer.metrics_path) == run_dir / "Burgers_metrics.jsonl"


def test_save_writes_artifact_and_metrics_in_run_directory(trainer: Trainer) -> None:
    """Artifacts, metrics, and checkpoints use the centralized paths."""

    component = SimpleNamespace(n_IC=1, export=lambda: {})
    config = SimpleNamespace(physics=trainer.physics.config, to_runtime_dict=lambda: {})
    Save(component, config, component, component, component, trainer, "done")
    trainer.latent_dynamics = component
    trainer._Save_Checkpoint(torch.nn.Linear(1, 1), iter=1)
    trainer._metrics_cache = [("loss/recon/total", 0.25)]
    trainer._flush_metrics_cache(epoch=1)

    artifact: Path = Path(trainer.results_dir) / "Burgers.npy"
    state: dict = numpy.load(artifact, allow_pickle=True).item()
    assert state["trainer"]["results_dir"] == trainer.results_dir
    assert state["trainer"]["figures_dir"] == trainer.figures_dir
    assert Path(trainer.metrics_path).is_file()
    assert Path(trainer.checkpoint_file).is_file()


def test_launch_config_is_copied_to_run_directory(
    trainer: Trainer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The launch configuration stays beside the artifact, not beside the figures."""

    source: Path = tmp_path / "example.yml"
    source.write_text("test: launch configuration\n", encoding="utf-8")
    component = SimpleNamespace(n_IC=1, export=lambda: {})
    config = SimpleNamespace(
        workflow=SimpleNamespace(use_restart=False), physics=trainer.physics.config,
        to_runtime_dict=lambda: {},
    )
    monkeypatch.setattr(sys, "argv", ["run_experiment.py", "--config", str(source)])
    monkeypatch.setattr(run_experiment, "validate_experiment_config", lambda raw: config)
    monkeypatch.setattr(
        run_experiment, "Initialize_Trainer",
        lambda *args: (trainer, component, component, component, component, component),
    )
    monkeypatch.setattr(run_experiment, "count_parameters", lambda *args: None)
    monkeypatch.setattr(run_experiment, "step", lambda *args: "done")
    run_experiment.main()

    assert (Path(trainer.results_dir) / source.name).read_bytes() == source.read_bytes()
    assert not (Path(trainer.figures_dir) / source.name).exists()


@pytest.mark.parametrize("path_kind", ["absolute", "cwd_relative", "outputs_relative"])
def test_analysis_resolves_artifact_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path_kind: str,
) -> None:
    """Analysis accepts absolute paths and paths relative to CWD or Outputs."""

    artifact: Path = tmp_path / "Outputs/saved_run/Burgers.npy"
    artifact.parent.mkdir(parents=True)
    artifact.touch()
    cwd: Path = tmp_path / "elsewhere"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.setattr(analyze_module, "PROJECT_DIR", tmp_path)
    # Stop after path resolution; no model or plotting work is needed for this check.
    def check_load(path: str, allow_pickle: bool) -> None:
        """Check the selected path and stop before artifact deserialization."""

        assert Path(path) == artifact
        assert allow_pickle is True
        raise RuntimeError("artifact path checked")

    monkeypatch.setattr(analyze_module.numpy, "load", check_load)
    paths: dict[str, str] = {
        "absolute": str(artifact),
        "cwd_relative": "../Outputs/saved_run/Burgers.npy",
        "outputs_relative": "saved_run/Burgers.npy",
    }
    with pytest.raises(RuntimeError, match="artifact path checked"):
        analyze_module.analyze_experiment(paths[path_kind])


def test_default_animation_paths_are_run_specific(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Standalone movies use Outputs; supplied paths remain unchanged."""

    monkeypatch.setattr(animate_module, "__file__", str(tmp_path / "src/HLaSDI/Plotting/Animate.py"))
    monkeypatch.setattr(animate_module.time, "strftime", lambda *args: "12_07_14_30_00")
    monkeypatch.setattr(animate_module.os, "getpid", lambda: 1234)
    expected: Path = tmp_path / "Outputs/solution_12_07_14_30_00_1234/Figures"
    # Replace movie rendering to test file routing without FFmpeg.
    def save_movie(*, save_dir: Path, fname: str, **kwargs: object) -> Path:
        """Write a placeholder movie in the selected directory."""

        path: Path = save_dir / fname
        path.touch()
        return path

    monkeypatch.setattr(animate_module, "_scalar_anim", save_movie)
    data: numpy.ndarray = numpy.zeros((2, 1, 3))
    positions: numpy.ndarray = numpy.zeros((2, 3))
    times: numpy.ndarray = numpy.arange(2)
    paths = animate_module.make_solution_movies(data, data, positions, times)
    assert all(path.parent == expected and path.is_file() for path in paths)
    custom: Path = tmp_path / "Outputs/existing_run/Figures"
    paths = animate_module.make_solution_movies(data, data, positions, times, save_dir=custom)
    assert all(path.parent == custom and path.is_file() for path in paths)
    assert not (tmp_path / "Figures").exists()


def test_tensorboard_default_stays_with_metrics(tmp_path: Path) -> None:
    """TensorBoard conversion keeps its files beside the run's metrics."""

    metrics_path: Path = tmp_path / "Outputs/test_run/Burgers_metrics.jsonl"
    assert default_logdir(metrics_path) == metrics_path.parent / "tb_runs"


@pytest.mark.parametrize("script_name", ["launch.slurm", "launch.flux"])
@pytest.mark.parametrize("workflow_status", [0, 7])
@pytest.mark.parametrize("root_source", ["explicit", "script", "submission", "environment"])
def test_batch_scripts_archive_outputs_together(
    tmp_path: Path, script_name: str, workflow_status: int, root_source: str,
) -> None:
    """Batch jobs keep Python logs and TensorBoard files in the selected run directory."""

    scripts_dir: Path = tmp_path / "scripts"
    for group in ("training", "evaluation", "utilities", "launch"):
        (scripts_dir / group).mkdir(parents=True)
    config_dir: Path = tmp_path / "configuration"
    config_dir.mkdir()
    (config_dir / "test.yml").write_text("test: true\n", encoding="utf-8")
    bin_dir: Path = tmp_path / ".venv/bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "activate").write_text("", encoding="utf-8")
    python: Path = bin_dir / "python"
    # Use the test interpreter for embedded Python. The temporary repo has no package.
    python.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "if sys.argv[1] == '-c' and 'import HLaSDI.Initialize' in sys.argv[2]:\n"
        "    sys.exit(0)\n"
        "os.execv(sys.executable, [sys.executable, *sys.argv[1:]])\n",
        encoding="utf-8",
    )
    python.chmod(0o755)
    (scripts_dir / "training/run_experiment.py").write_text(
        "from pathlib import Path\n"
        "import sys\n"
        "assert sys.argv[1:] == ['--config', str(Path('configuration/test.yml').resolve())]\n"
        "assert Path(sys.argv[2]).read_text() == 'test: true\\n'\n"
        "run_dir = Path('Outputs/test_run').resolve()\n"
        "run_dir.mkdir(parents=True)\n"
        "print(f'Results directory:     {run_dir}', file=sys.stderr)\n"
        "print('training stdout')\n"
        "(run_dir / 'test.yml').write_text('config')\n"
        "(run_dir / 'Burgers_metrics.jsonl').write_text('{}')\n"
        + ("(run_dir / 'Burgers.npy').touch()\n" if workflow_status == 0 else "")
        + f"sys.exit({workflow_status})\n",
        encoding="utf-8",
    )
    (scripts_dir / "evaluation/analyze_experiment.py").write_text(
        "from pathlib import Path\n"
        "import sys\n"
        "figures = Path(sys.argv[2]).parent / 'Figures'\n"
        "figures.mkdir()\n"
        "(figures / 'test.png').touch()\n"
        "print('analysis stdout')\n",
        encoding="utf-8",
    )
    (scripts_dir / "utilities/jsonl_to_tensorboard.py").write_text(
        "from pathlib import Path\n"
        "import sys\n"
        "logdir = Path(sys.argv[3])\n"
        "logdir.mkdir(parents=True)\n"
        "(logdir / 'events.test').touch()\n",
        encoding="utf-8",
    )
    script: str = (PROJECT_DIR / "scripts/launch" / script_name).read_text(encoding="utf-8")
    script = script.replace('LoadLCModules="true"', 'LoadLCModules="false"')
    if root_source == "explicit":
        script = script.replace('RepositoryRoot=""', f'RepositoryRoot="{tmp_path}"')
    script = "\n".join('Config="test.yml"' if line.startswith('Config=') else line for line in script.splitlines())
    batch_file: Path = (
        scripts_dir / "launch" / script_name if root_source == "script"
        else tmp_path / script_name
    )
    batch_file.write_text(script, encoding="utf-8")
    outside_dir: Path = tmp_path / "outside"
    outside_dir.mkdir()
    env: dict[str, str] = {
        key: value for key, value in os.environ.items()
        if key not in {"HLASDI_REPO_ROOT", "SLURM_SUBMIT_DIR", "FLUX_SUBMIT_CWD", "FLUX_JOB_CWD"}
    }
    if root_source == "submission":
        env["SLURM_SUBMIT_DIR" if script_name.endswith("slurm") else "FLUX_SUBMIT_CWD"] = str(tmp_path)
    elif root_source == "environment":
        env["HLASDI_REPO_ROOT"] = str(tmp_path)
    completed: subprocess.CompletedProcess[str] = subprocess.run(
        ["bash", str(batch_file)], cwd=outside_dir, env={**env, "MPLBACKEND": "Agg"},
        capture_output=True, text=True, timeout=30,
    )

    assert completed.returncode == workflow_status, completed.stdout + completed.stderr
    run_dir: Path = tmp_path / "Outputs/test_run"
    assert len(list(run_dir.glob("*_stdout.txt"))) == 1
    assert len(list(run_dir.glob("*_stderr.txt"))) == 1
    assert not list(tmp_path.glob("*_stdout.txt"))
    assert not list(tmp_path.glob("*_stderr.txt"))
    assert (run_dir / "tb_runs/events.test").is_file()
    assert (run_dir / "Figures/test.png").is_file() is (workflow_status == 0)
    assert not (tmp_path / "tb_runs").exists()
    assert not (tmp_path / "results").exists()
    assert not (tmp_path / "Figures").exists()
