# Library structure and Python use

[Back to overview](../README.md)

## Repository map

```text
src/HLaSDI/       # Importable scientific library
scripts/
  training/      # Training and restart entry point
  evaluation/    # Artifact evaluation and plotting
  launch/        # Scheduler templates and LC environment helper
  utilities/     # Metrics conversion and source counts
configuration/   # YAML experiment configurations
Test/            # Automated tests and diagnostic notebooks
documentation/   # User and development guides
Outputs/         # Generated run directories; not source code
```

[`Initialize.py`](../src/HLaSDI/Initialize.py) builds concrete components from
validated configurations. [`Schemas.py`](../src/HLaSDI/Schemas.py) defines the
configuration types and consistency checks. These are the two integration
points to read before [adding a subclass](extending.md).

## Component responsibilities

A full-order model (FOM) produces high-dimensional simulation data. A reduced-order
model (ROM) combines an encoder/decoder with a latent ordinary differential
equation (ODE).

| Directory and base class | Responsibility | Implementations |
| --- | --- | --- |
| `Physics/Physics.py`: `Physics` | Initial conditions, spatial metadata, and FOM trajectories | Python solvers, HDF5-backed Thermal, and PyMFEM wrappers |
| `EncoderDecoder/EncoderDecoder.py`: `EncoderDecoder` | Map FOM components to and from latent space | `Autoencoder`, `Autoencoder_Pair`, `CNN_3D_Autoencoder` |
| `LatentDynamics/LatentDynamics.py`: `LatentDynamics` | Coefficient state, losses, right-hand side, and latent simulation | SINDy, DampedSpring, SwitchSINDy, CABLE, SOME, and weak variants |
| `Trainer/Trainer.py`: `Trainer` | Train rounds, normalization, optimization, checkpoints, metrics | First/Second Order Rollout and Weak trainers |
| `Sample/Sampler.py`: `Sampler` | Generate missing data and choose new training parameters | FOM variance/error, ROM discrepancy, and random sampling |
| `ParameterSpace/ParameterSpace.py`: `ParameterSpace` | Ordered parameter axes and training/testing rows | `GridParameterSpace`, `RandomParameterSpace` |
| `Interpolate/Interpolate.py`: `Interpolate` | Predict native coefficient dictionaries at new parameters | `GPInterpolate` |

`Rollouts/` provides mean and sampled latent rollouts. `Plotting/` provides metrics,
plots, and animations. `Utilities/` provides finite differences, ODE integrators,
logging, optimization helpers, and statistics. `Enums.py` defines workflow states.

## Data and shape contracts

- `n_p` is the number of parameters. Parameter arrays are float64 NumPy arrays
  with shape `(n_points, n_p)`. Columns follow `param_space.param_names`.
  The last parameter changes fastest in the Cartesian testing grid.
- `Frame_Shape` is the shape of one FOM frame. A trajectory component has shape
  `(n_t, *Frame_Shape)`. Time grids are one-dimensional; trajectory lengths can
  differ between parameter rows.
- `n_IC` counts the state/derivative components. For a second-order model the
  components are `(u, u_dot)`. Physics, encoder/decoder, dynamics, and trainer
  must use the same count.
- `n_z` is the latent dimension. Encoded trajectory components normally have
  shape `(n_t, n_z)`. A latent initial-condition component has shape `(n_z,)`.
- `Encode(*Xs)` returns a tuple of latent components. `Eval_Decoder(i, *Zs)`
  evaluates one decoder stage. Base `Decode(*Zs)` combines active stages with
  `Decoder_Weight` and `Decoder_Active`.
- The parameter-space API provides `n_train()`, `n_test()`, and
  `appendTrainSpace(...)`. Appending preserves row order and rejects duplicates.
  Restarts restore the resolved axes and arrays, not a new random draw.

Uniform time grids use uniform-grid finite differences. Nonuniform grids use
the nonuniform methods where supported. Set `Uniform_t_Grid` correctly; do not
claim uniform spacing for irregular data. Device conversions and array copies
can be expensive inside a training loop.

## Latent-dynamics ownership

The dynamics object, not the trainer, owns coefficients and latent-dynamics
losses. Optimizers combine encoder/decoder parameters with
`latent_dynamics.parameters()`.

`InterpolatableLatentDynamics` extends the base class with:

```python
train_coefs: dict[tuple[float, ...], dict[str, torch.Tensor]]
```

The outer key is the exact training parameter tuple. Native coefficient names
include `A`, `b` for SINDy; `K`, `C`, `b` for DampedSpring; and before/after
matrices and biases for SwitchSINDy. `set_train_coefs` stores trainable leaf
tensors. Missing training entries are errors; initialize them through the
data-generation path before optimization.

The dynamics object also owns its interpolator. Training rows use exact stored
coefficients. Other rows use posterior means, or samples when `sample=True`.
The interpolator requires consistent coefficient names and shapes across rows.

CABLE and SOME instead own global expert tensors and gate networks. These models
are deterministic and do not use per-row `train_coefs` or a GP posterior.
`WeakLatentDynamics` supplies test-function machinery for weak residuals;
concrete weak variants retain the corresponding ODE and coefficient structure.

`compute_losses(Latent_States, t_Grid, step_in_round, params)` returns an
`LD_Loss_Container`. Its `losses` keys must exactly match the configured LD loss
weights, with scalar tensor values. Models detach scalar diagnostic metrics
from the gradient computation.
`step_in_round` counts completed updates in the current round, not global epochs.

`RHS(Z, t_Grid, params, sample)` evaluates the highest derivative. It preserves
the input backend, dtype, device, and leading dimensions. `simulate(...)` returns
one list of latent trajectory components per parameter row. Always supply
`time_domain`: it is the full reference time grid for each row, even when
`t_Grid` contains only a rollout window. Time-gated models use it for consistent
time scaling; autonomous models accept it for interface consistency.

## Use the Python library

Start Python with `PYTHONPATH=src` as described in [Installation](installation.md).
To create components without starting the full training workflow:

```python
from pathlib import Path

import yaml

from HLaSDI.Initialize import Initialize_Trainer
from HLaSDI.Schemas import ExperimentConfig, validate_experiment_config

config_path: Path = Path("configuration/Explicit.yml")
config: ExperimentConfig = validate_experiment_config(
    yaml.safe_load(config_path.read_text(encoding="utf-8"))
)
trainer, sampler, param_space, physics, encoder_decoder, latent_dynamics = (
    Initialize_Trainer(config, restart_dict={}, make_restart_checkpoint=False)
)
```

Initialization creates run directories but does not generate all trajectories
or run optimization. To run one round, call
`sampler.Generate_Training_Data(trainer)` and then `trainer.train()`.
The command-line training script handles the full state cycle and artifact save.

For simulation after coefficient initialization or artifact loading:

```python
trajectories = latent_dynamics.simulate(
    IC=latent_initial_conditions,
    t_Grid=rollout_time_grids,
    params=parameter_rows,
    time_domain=full_time_grids,
    sample=False,
)
```

Here the initial conditions and time grids are lists ordered like the parameter
rows. Each initial-condition entry is a list of `n_IC` vectors with shape `(n_z,)`.
Use [Evaluation](evaluation.md) to load and analyze complete saved experiments.
