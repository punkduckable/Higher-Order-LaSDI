# Training scripts

[Back to overview](../README.md)

## `scripts/training/run_experiment.py`

This script validates a YAML configuration, creates the library components,
generates full-order model (FOM) trajectories, trains the reduced-order model
(ROM), and selects additional training parameters. It saves an experiment
artifact. It **does not run the separate plotting and evaluation script**.

### Run an experiment

First [install the environment](installation.md). Copy a configuration from
[`configuration/`](../configuration/) and set its device, data paths, and training budget.
The configuration budgets are research runs, not short smoke tests.

```bash
.venv/bin/python scripts/training/run_experiment.py --config configuration/Explicit.yml
```

Supply `--config`. A relative configuration path is relative to the current
working directory. The script finds `src/` and writes outputs relative to the
repository, even when you invoke it from another directory.

The workflow state cycle is:

```text
RunSample → Train → PickSample → RunSample → ... → Complete
```

`RunSample` generates missing trajectories and initializes latent coefficients.
`Train` runs a training round. `PickSample` selects the next parameter row.
When no candidate remains, training can continue without adding a row.
`trainer.max_iter` sets the total optimization budget. `n_iter` sets the normal
round length during greedy sampling. Sampling is allowed after a round whose
completed epoch count is at or below `max_greedy_iter`. If a regular round 
would end after `max_greedy_iter`, that round continues to `max_iter` instead;
It uses the same training set and does not restart the optimizer, learning-rate 
warmup, or rollout curricula at the cutoff. 

For example, with `n_iter: 1000`, `max_greedy_iter: 2500`, and `max_iter: 6000`,
sampling can occur after epochs 1000 and 2000. The third round runs from epoch 
2000 to 6000. If `max_gtreedy_iter` was instead 3000, the third round would 
end at epoch 3000, initiate another round of greedy sampling, and a forth 
round would then run from epoch 3000 to 6000. 

Training-data noise is drawn once per round. If candidates run out before the 
cutoff, normal rounds still continue until the extension rule applies.

### Outputs

Each new training run creates `Outputs/<run_ID>/`. The run ID includes the
physics type, time, and process ID. The Trainer prints the absolute path as
`Results directory:` in the log.

```text
Outputs/<run_ID>/
├── <physics_type>.npy          # Experiment state for analysis and restart
├── <configuration>.yml        # Copy of the launch configuration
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
archive Python logs and run evaluation and TensorBoard conversion.

### Restart training

HLaSDI can resume training from a saved artifact. In the configuration for the
next run, set:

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
