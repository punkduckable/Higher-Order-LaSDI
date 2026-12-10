"""Check relocated script entry points without running a training experiment."""

import os
from pathlib import Path
import subprocess
import sys

import pytest


PROJECT_DIR: Path = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("script_path", [
    "scripts/training/run_experiment.py",
    "scripts/evaluation/analyze_experiment.py",
    "scripts/utilities/jsonl_to_tensorboard.py",
])
def test_cli_help_from_another_directory(tmp_path: Path, script_path: str) -> None:
    """Resolve package imports from the script location, not the caller's directory."""

    env: dict[str, str] = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    completed: subprocess.CompletedProcess[str] = subprocess.run(
        [sys.executable, str(PROJECT_DIR / script_path), "--help"],
        cwd=tmp_path, env={**env, "MPLBACKEND": "Agg"},
        capture_output=True, text=True, timeout=30,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "usage:" in completed.stdout
    assert not (tmp_path / "Outputs").exists()


def test_source_counter_from_another_directory(tmp_path: Path) -> None:
    """Count the repository's Python files after moving the utility one level deeper."""

    files: list[Path] = [
        path for directory in ("src", "scripts", "Test")
        for path in (PROJECT_DIR / directory).rglob("*.py")
    ]
    expected_lines: int = sum(
        len(path.read_text(encoding="utf-8").splitlines()) for path in files
    )
    completed: subprocess.CompletedProcess[str] = subprocess.run(
        [sys.executable, str(PROJECT_DIR / "scripts/utilities/count_source_lines.py")],
        cwd=tmp_path, capture_output=True, text=True, timeout=10,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.splitlines()[-1].strip() == (
        f"{expected_lines}  total ({len(files)} files)"
    )
    assert "scripts/training/run_experiment.py" in completed.stdout
    assert "scripts/utilities/count_source_lines.py" in completed.stdout


@pytest.mark.parametrize("script_name", ["launch.slurm", "launch.flux", "env_lc.sh"])
def test_launch_shell_syntax(script_name: str) -> None:
    """Parse launch scripts without submitting a scheduler job or loading modules."""

    completed: subprocess.CompletedProcess[str] = subprocess.run(
        ["bash", "-n", str(PROJECT_DIR / "scripts/launch" / script_name)],
        capture_output=True, text=True, timeout=10,
    )
    assert completed.returncode == 0, completed.stderr


def test_lc_helper_resolves_environment_from_its_location(tmp_path: Path) -> None:
    """Source the helper outside the repository with a test module command."""

    launch_dir: Path = tmp_path / "scripts/launch"
    launch_dir.mkdir(parents=True)
    helper: Path = launch_dir / "env_lc.sh"
    helper.write_text(
        (PROJECT_DIR / "scripts/launch/env_lc.sh").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    bin_dir: Path = tmp_path / ".venv/bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "activate").write_text("export HLASDI_TEST_ACTIVATED=yes\n", encoding="utf-8")
    outside_dir: Path = tmp_path / "outside"
    outside_dir.mkdir()
    completed: subprocess.CompletedProcess[str] = subprocess.run(
        ["bash", "-c", 'module() { :; }; source "$1"; printf "%s" "$HLASDI_TEST_ACTIVATED"',
         "test-lc-helper", str(helper)],
        cwd=outside_dir, capture_output=True, text=True, timeout=10,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == "yes"


@pytest.mark.parametrize("script_name", ["launch.slurm", "launch.flux"])
def test_launch_stops_when_core_imports_fail(tmp_path: Path, script_name: str) -> None:
    """Do not start training when the selected Python environment cannot load the library."""

    training_dir: Path = tmp_path / "scripts/training"
    training_dir.mkdir(parents=True)
    (training_dir / "run_experiment.py").touch()
    examples_dir: Path = tmp_path / "examples"
    examples_dir.mkdir()
    (examples_dir / "test.yml").touch()
    bin_dir: Path = tmp_path / ".venv/bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "activate").touch()
    python: Path = bin_dir / "python"
    python.write_text("#!/bin/bash\nexit 7\n", encoding="utf-8")
    python.chmod(0o755)
    script: str = (PROJECT_DIR / "scripts/launch" / script_name).read_text(encoding="utf-8")
    script = script.replace('RepositoryRoot=""', f'RepositoryRoot="{tmp_path}"')
    script = script.replace('LoadLCModules="true"', 'LoadLCModules="false"')
    script = "\n".join('Example="test.yml"' if line.startswith('Example=') else line for line in script.splitlines())
    batch_file: Path = tmp_path / script_name
    batch_file.write_text(script, encoding="utf-8")
    completed: subprocess.CompletedProcess[str] = subprocess.run(
        ["bash", str(batch_file)], cwd=tmp_path,
        capture_output=True, text=True, timeout=10,
    )
    assert completed.returncode == 2
    assert "cannot import the HLaSDI workflow dependencies" in completed.stderr
    assert not (tmp_path / "Outputs").exists()
    assert "Launching training" not in completed.stdout
