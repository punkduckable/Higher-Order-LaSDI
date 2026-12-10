# Installation

[Back to overview](../README.md)

## Python environment

Use Python 3.10–3.12. We recommend Python 3.11, especially for PyMFEM.
Install [uv](https://docs.astral.sh/uv/getting-started/installation/) if your
system does not have it. From the repository root, run:

```bash
uv sync --python 3.11 --extra dev --extra viz
```

`uv sync` creates the `.venv/` Python environment. It reads dependency requirements
from `pyproject.toml`. The lockfile `uv.lock` specifies the versions to install.
These Python dependencies include PyTorch, NumPy, SciPy, scikit-learn, Pydantic,
PyYAML, h5py, and Matplotlib.
See [`pyproject.toml`](../pyproject.toml) for the version constraints.

| Extra | Purpose |
| --- | --- |
| `dev` | pytest for the test suite |
| `viz` | TensorBoard and its setuptools dependency |
| `notebooks` | Jupyter for the notebooks in `Test/` |
| `pymfem` | PyMFEM build prerequisites; **does not install PyMFEM itself** |

Use multiple `--extra` options when you need several groups. The `pymfem` extra
installs build prerequisites only. Build PyMFEM separately to obtain the `mfem`
Python package. See [PyMFEM installation](pymfem.md) for the build instructions.

On a shared system with a small home quota, set `UV_CACHE_DIR` to a writable
directory on large storage before you run uv. Do not change the lockfile for
routine installation.

## Run commands

```bash
.venv/bin/python scripts/training/run_experiment.py --help
```

You can also use `uv run python ...` when the environment contains only the
Python dependencies from `pyproject.toml`. This command can sync the environment
before it starts Python.

After a manual PyMFEM build, use `.venv/bin/python` or
`uv run --no-sync python ...`. A sync can replace source-built mpi4py or remove
PyMFEM because `pyproject.toml` does not list `mfem` as a dependency.

## Import HLaSDI

The repository contains the `HLaSDI` Python package, but `uv sync` installs only
its dependencies. The setting `tool.uv.package = false` tells uv not to install
HLaSDI itself.

The repository scripts add `src/` to Python's import search path. For interactive
use, add that directory with `PYTHONPATH`:

```bash
PYTHONPATH=src .venv/bin/python
```

Then use imports such as `from HLaSDI.Initialize import Initialize_Trainer`.
See [Library structure](library_structure.md) for a Python example.

## Solver and device requirements

- `Explicit`, `Burgers`, and `Burgers2D` use the core environment.
- `Advection`, `WaveEquation`, `KleinGordon`, `Telegraphers`, and
  `NonlinearElasticity` solvers require [PyMFEM](pymfem.md).
- `Thermal` configurations load external HDF5 data. Set their data paths before
  you start training.
- Many example configurations select `trainer.device: cuda:0`. Set it to `cpu`
  if CUDA is not available. A scheduler GPU request does not set this value.

## Install FFmpeg for animations

The `viz` extra installs TensorBoard support. It does **not** install FFmpeg.
Matplotlib's `FFMpegWriter` starts the separate `ffmpeg` executable to create
MP4 files. A Python writer interface does not include that executable.

Install FFmpeg through your operating system's package manager or load an
FFmpeg module on your cluster. `PATH` lists the directories where the shell
looks for executable files. The directory that contains `ffmpeg` must appear
in `PATH` for the default Matplotlib writer configuration.

Check the environment that you will use for animation:

```bash
ffmpeg -version
.venv/bin/python -c 'from matplotlib.animation import writers; print(writers.is_available("ffmpeg"))'
```

The first command must find FFmpeg. The second command must print `True`.
Training and PNG plots do not require FFmpeg.

Proceed to [Configuration](configuration.md), [Training](training.md), or
[Cluster launch](launch.md).
