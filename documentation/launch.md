# Launch scripts

[Back to overview](../README.md)

## Script inventory

| Script | Purpose |
| --- | --- |
| `scripts/launch/launch.slurm` | Submit the experiment workflow to SLURM |
| `scripts/launch/launch.flux` | Submit the experiment workflow to Flux |
| `scripts/launch/env_lc.sh` | Load LC modules and activate `.venv` in an interactive shell |

LC means Livermore Computing. These files are site templates, not portable
scheduler defaults. Edit their scheduler and user settings for your machine.

## Prepare and submit

1. [Install](installation.md) the project into `.venv/`. Install
   [PyMFEM](pymfem.md) if the selected `Physics` model requires it.
2. In section 1 of the batch script, set the queue or partition, account or bank,
   resource requests, and wall time. SLURM currently requests one GPU. Check the
   Flux GPU allocation rules for your queue; its template does not specify an
   explicit GPU count.
3. In section 2, set `Config` to a file name in `configuration/` with the `.yml`
   extension.
4. Set the YAML device, paths, and training budget. Allow wall time for analysis
   and animations after training.
5. Submit from the repository root:

```bash
sbatch scripts/launch/launch.slurm
# Or, on a Flux system:
flux batch scripts/launch/launch.flux
```

The scripts invoke `.venv/bin/python` directly. They do not install dependencies
or run `uv sync`. The core import check stops the job if the Python workflow
dependencies cannot load. This check imports `HLaSDI.Initialize`, which also
imports available optional physics modules. If an installed PyMFEM cannot load
its shared libraries, the check stops the job before training. The workflow
also checks whether it can construct the physics component selected by the YAML.

## User settings

| Setting | Meaning |
| --- | --- |
| `Config` | File name inside `ConfigDir`; do not include directory components |
| `RepositoryRoot` | Absolute checkout path; leave empty for automatic detection |
| `ConfigDir` | YAML directory, initially `configuration/`; relative paths use the repository root |
| `STDOUT_FILE`, `STDERR_FILE` | Python log names, including the scheduler job ID |
| `LoadLCModules` | Set to `false` when you supply the environment yourself |
| `LCCompilerModule`, `LCMPIModule` | Modules used to build and run MPI-dependent packages |

The selected Python device comes from the YAML configuration, not the scheduler
directives. Use the same MPI implementation for mpi4py, PyMFEM, and the job.

## Repository path detection

Schedulers can execute a copy of the script outside the checkout. The batch
scripts test these candidates in order:

1. `RepositoryRoot`, if set.
2. The environment variable `HLASDI_REPO_ROOT`, if set.
3. The submission directory: `SLURM_SUBMIT_DIR` for SLURM. Flux uses the first
   nonempty value among `FLUX_SUBMIT_CWD`, `FLUX_JOB_CWD`, and the current directory.
4. The repository path two levels above the script directory.
5. The script directory, for a copy placed at the repository root.

A candidate must contain `scripts/training/run_experiment.py`. The job stops
with status 2 if no candidate is valid. Submit from the root or set an explicit
root when your scheduler does not preserve submission metadata.

## Job stages and failure handling

The numbered section dividers in each script follow this sequence:

1. Read scheduler and user settings.
2. Resolve the repository and load the module environment.
3. Check the YAML path, `.venv`, and core Python imports.
4. Run [training](training.md) and record its exit status.
5. Read this run's output path from the Python logs. Select a new `.npy` artifact
   from that directory and run [analysis](evaluation.md).
6. Move Python stdout/stderr logs into the run directory without replacing
   existing files.
7. Convert the newest run metrics file into `Outputs/<run_ID>/tb_runs/`.
8. Return the training failure status, or the analysis status if training passed.

The script skips analysis after training failure. If the script cannot find the
output directory, the Python logs stay in the repository root. Scheduler logs stay
at their configured output locations.

## Interactive LC environment

Edit the module settings in `env_lc.sh`, then source it:

```bash
source scripts/launch/env_lc.sh
```

This script changes modules and activates the repository's `.venv` in the current
shell. It does not submit a job or build PyMFEM. Its module settings must match the
batch scripts. The helper selects `.venv` and the MVAPICH2 modules in the batch
templates. Check these settings against your build environment before use.
