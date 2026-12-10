# Evaluation scripts

[Back to overview](../README.md)

## `scripts/evaluation/analyze_experiment.py`

This script loads a trained experiment, evaluates ROM rollouts against FOM
solutions, and generates error heatmaps, latent trajectory plots, and supported
solution animations. It uses the configuration stored in the artifact.
It does not run a training round or write a restart checkpoint.

```bash
MPLBACKEND=Agg .venv/bin/python scripts/evaluation/analyze_experiment.py \
  --artifact "Outputs/<run_ID>/<physics_type>.npy"
```

`--artifact` is required. Use the experiment `.npy` file, not
`checkpoint/checkpoint.pt`. The script accepts:

- An absolute path.
- A path relative to the current working directory.
- `<run_ID>/<physics_type>.npy` relative to `Outputs/`, if the supplied relative
  path does not exist in the current working directory.

Only load trusted artifacts. Loading uses NumPy with `allow_pickle=True`.

## Options and outputs

| Option | Effect |
| --- | --- |
| `--relative-error-plot` | Also compare FOM solutions within the training set |
| `--help` | Show command-line help |

HLaSDI writes all figures to `Outputs/<run_ID>/Figures/`. Analysis uses the 
saved run ID, so figures stay with the training artifact. Plot types depend on 
the physics solver and parameter space. For stochastic latent dynamics, analysis 
also computes uncertainty statistics from coefficient samples. Deterministic models
do not provide the same posterior uncertainty interpretation.

Use `MPLBACKEND=Agg` for batch or headless execution. MP4 output requires FFmpeg.
PyMFEM artifacts require the same solver environment used for training; see
[PyMFEM installation](pymfem.md).

Analysis can be expensive: test-grid FOM generation, ROM rollouts, and animation
rendering are separate from optimization. The [launch scripts](launch.md) include
this work in the job wall time.

Note that plotting is not the only way to evaluate a trained ROM. HLaSDI 
trainers record extensive metrics during training; you can visualize these 
without FOM evaluation using the [TensorBoard utility](utilities.md).
