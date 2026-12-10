# Training scripts

[Back to overview](../README.md)

## `scripts/training/run_experiment.py`

This script validates a YAML configuration, creates the library components,
generates full-order model (FOM) trajectories, trains the reduced-order model
(ROM), and selects additional training parameters. It saves an experiment
artifact. It **does not run the separate plotting and evaluation script**.

### Run an experiment

First [install the environment](installation.md). Copy a configuration from
[`examples/`](../examples/) and set its device, data paths, and training budget.
The example budgets are research runs, not short smoke tests.

```bash
.venv/bin/python scripts/training/run_experiment.py --config examples/Explicit.yml
```

`--config` is required. A relative configuration path is relative to the current
working directory. The script finds `src/` and writes outputs relative to the
repository, even when you invoke it from another directory.

The workflow state cycle is:

```text
RunSample → Train → PickSample → RunSample → ... → Complete
```

`RunSample` generates missing trajectories and initializes latent coefficients.
`Train` runs a training round. `PickSample` selects the next parameter row.
When candidates are exhausted, training can continue without adding a row.
`trainer.max_iter` sets the total optimization budget; `n_iter` sets the number 
of epochs per round; `max_greedy_iter` sets the maximum epoch at which we 
run sampling. Above this epoch number, sampling is disabled (later rounds of
training use the same training set).

### Outputs

Each new training run creates `Outputs/<run_ID>/`. The run ID includes the
physics type, time, and process ID. The Trainer prints the absolute path as
`Results directory:` in the log.

```text
Outputs/<run_ID>/
├── <physics_type>.npy          # Experiment state for analysis and restart
├── <example>.yml               # Copy of the launch configuration
├── <physics_type>_metrics.jsonl
└── checkpoint/
    └── checkpoint.pt          # Selected training checkpoint
```

The `.npy` artifact contains the validated configuration, parameter space,
physics state, encoder/decoder state, latent dynamics, trainer state, and next
workflow step. The `.pt` checkpoint is internal training state; it is not the
input to the analysis CLI. See [Configuration](configuration.md) for checkpoint
eligibility rules.

Direct execution writes logs to the console. [Launch scripts](launch.md) also
archive Python logs and run evaluation and TensorBoard conversion. Existing
outputs in legacy `results/`, `Figures/`, and `checkpoint/` directories are not
moved by this reorganization.

### Restart training

HLaSDI can resume training from a saved artifact. To do this, in the 
configuration used for the next run, set:

```yaml
workflow:
  use_restart: true
  restart_file: Outputs/<run_ID>/<physics_type>.npy
```

Run the same command with that configuration. A relative restart path is relative
to the repository root. A restarted training run creates a **new** run directory.
Keep the component configuration compatible with the saved state.

Only load trusted artifacts. The `.npy` format uses Python pickle data.

Next: [Evaluate the artifact](evaluation.md) or [inspect scalar metrics](utilities.md).
