# Installation

[Back to overview](../README.md)

## Python environment

Use Python 3.10–3.12. Python 3.11 is recommended, especially for PyMFEM.
Install [uv](https://docs.astral.sh/uv/getting-started/installation/) if it is
not available. From the repository root, run:

```bash
uv sync --python 3.11 --extra dev --extra viz
```

This creates `.venv/` from `pyproject.toml` and `uv.lock`. The core dependencies
include PyTorch, NumPy, SciPy, scikit-learn, Pydantic, PyYAML, h5py, and Matplotlib.
See [`pyproject.toml`](../pyproject.toml) for the version constraints.

| Extra | Purpose |
| --- | --- |
| `dev` | pytest for the test suite |
| `viz` | TensorBoard and its setuptools dependency |
| `notebooks` | Jupyter for the notebooks in `Test/` |
| `pymfem` | PyMFEM build prerequisites; **does not install PyMFEM itself** |

Use multiple `--extra` options when you need several groups. The `pymfem` 
dependency is considerably trickier and requires the user to manually build
a working `pymfem` installation; `--extra pymfem` only installs prerequisites 
for `pymfem`, not `pymfem` itself. See [`pymfem.md`](../pymfem.md) for details. 

On a shared system with a small home quota, set `UV_CACHE_DIR` to a writable 
directory on large storage before you run uv. Do not change the lockfile for 
routine installation.

## Run commands

```bash
.venv/bin/python scripts/training/run_experiment.py --help
```

You can also use `uv run python ...` for experiments that do not use `pymfem`.
For experiments that require `pymfem`, use `.venv/bin/python` or 
`uv run --no-sync python ...`. A new sync can replace source-built MPI packages
(such as `pymfem`)that is not in the project dependencies.

The project is not installed as a Python package (`tool.uv.package = false`).
The Python scripts add `src/` to their import path. For interactive use, set the
import path explicitly:

```bash
PYTHONPATH=src .venv/bin/python
```

Then use imports such as `from HLaSDI.Initialize import Initialize_Trainer`.
See [Library structure](library_structure.md) for a Python example.

## Solver and device requirements

- `Explicit`, `Burgers`, and `Burgers2D` use the core environment.
- `Advection`, `wave`, `Klein–Gordon`, `Telegraphers`, and 
  `nonlinear elasticity` solvers require [PyMFEM](pymfem.md).
- `Thermal` configurations load external HDF5 data. Set their data paths before
  you start training.
- MP4 animations require FFmpeg on `PATH`. Install it through your system
  package manager or module system.
- Many example configurations select `trainer.device: cuda:0`. Set it to `cpu`
  if CUDA is not available. A scheduler GPU request does not set this value.

Proceed to [Configuration](configuration.md), [Training](training.md), or
[Cluster launch](launch.md).
