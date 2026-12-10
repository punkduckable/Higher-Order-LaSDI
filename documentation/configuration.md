# Configuration

[Back to overview](../README.md)

## Start with an example

Every configuration file requires seven sections:

- `trainer`: Defines the number of epochs, number of rounds of training, and the loss functions (and their weights).
- `workflow`: Specifies if we should resume training from a save or start from scratch.
- `sampler`: Defines how we sample a new training example at the end of each round of training.
- `parameter_space`: Defines the parameter names, grid of testing parameter values, and initial training set.
- `EncoderDecoder`: Defines the architecture of the neural networks that map between the full order and latent spaces.
- `latent_dynamics`: Defines the latent dynamics model used in the `EncoderDecoder` latent space.
- `physics`: Defines the full order model whose simulations we train off of.

There are a lot of settings. When defining a new config file, we recommend 
beginning with and modifying a pre-written YAML file from 
[`examples/`](../examples/) rather than writing a complete configuration 
from scratch. Note that names are case-sensitive.

[`Schemas.py`](../src/HLaSDI/Schemas.py) defines the accepted fields and validates
cross-component constraints. Unknown fields are rejected. A `type` usually
selects a same-named settings block. For example:

```yaml
EncoderDecoder:
  type: ae
  trainable: true
  ae:
    n_Decoders: 1
    hidden_widths: [100, 100]
    activations: [tanh, tanh]
    latent_dimension: 10
```

These snippets are **sections**, not complete experiment configurations.

## Choose compatible components

`n_IC` is the number of state components needed for an initial condition.
First-order systems use one component. Second-order systems use state and first
time derivative. Every `Physics`, `EncoderDecoer`, and `LatentDynamics` 
sub-class has a specific `n_IC`. HLaSDI will only run of all three agree.

HLaSDI ships with several pre-defined trainers, Encoder/Decoders, and latent
dynamics models. The table below lists them:

| Component | First order (`n_IC = 1`) | Second order (`n_IC = 2`) |
| --- | --- | --- |
| Encoder/decoder | `ae`, `autoencoder`, or a `cnn_3d` alias | `pair`, `autoencoder_pair` |
| Strong trainer | `First_Order_Rollout` | `Second_Order_Rollout` |
| Weak trainer | `First_Order_Weak` | `Second_Order_Weak` |
| Interpolatable dynamics | `sindy`, `switch`, and `_w` variants | `spring`, `spring_w` |
| Global expert dynamics | `cable`, `cable_w` | `some`, `some_w` |

Weak trainers require a `weak form` latent-dynamics model, which usually have
names ending in `_w`. Weak form changes the training residual, not the 
simulated differential equation. Switching SINDy requires a physics object 
with `switch_time`; currently this is `Thermal`.

The examples include Explicit, Burgers, Burgers2D, Thermal, Advection,
WaveEquation, KleinGordon, Telegraphers, and NonlinearElasticity. Check each
file's actual `physics.type`: a file name does not define the component order.
See [Installation](installation.md) for external data and solver requirements.

## Parameter space and sampling

In HLaSDI, one specifies the set of testing parameters by defining the set 
of parameters and the set of values each one can take on. The testing space
is defined to be the Cartesian product of the possible parameter values.

Each parameter axis uses `test_space_type: uniform`, `list`, or `file`. 
Values must be finite, strictly increasing, and distinct at `rtol=1e-12`, 
`atol=1e-14`. Axes are not sorted or deduplicated automatically.

```yaml
parameter_space:
  type: grid
  parameters:
    - name: A
      test_space_type: list
      list: [0.9, 1.0, 1.1]
    - name: w
      test_space_type: uniform
      min: 0.23
      max: 0.27
      sample_size: 3
      log_scale: false
  test_space:
    type: grid
  grid:
    points_per_axis:
      A: 2
      w: 2
```

`parameter_space.type` controls only the **initial training set**:

- `grid`: specify one initial count per axis in `grid.points_per_axis`.
  For `P` testing values and `N` training values, require `2 <= N <= P` and
  `(P - 1) % (N - 1) == 0`. A singleton axis requires `P = N = 1`.
  Selection uses equal index strides, not equal physical spacing.
- `random`: replace the `grid` block with
  `random: {n_points: 4, seed: 1234}`. Both fields are required. Selection is
  without replacement and does not guarantee boundary coverage.

`sampler.type` controls how Trainers sample new training parameters after 
each round of training: 

| Sampler | Selection rule and settings |
| --- | --- |
| `FOM_Variance` | Largest decoded predictive variance; requires stochastic dynamics and `FOM_Variance.n_samples` |
| `FOM_Rollout` | Largest error against FOM data; configure `sample_test_LD`, `normalized_FOM`, and `error_normalization` in its settings block |
| `ROM_Discrepancy` | Latent right-hand-side discrepancy; no settings block |
| `Random` | Seeded selection without replacement; requires `Random.seed` |

For `FOM_Rollout`, supply `n_samples` when `sample_test_LD: true`; omit it for
posterior-mean scoring. Use distinct seeds for initial random selection and
the `Random` sampler. These generators do not change NumPy's global random state.
Fixing those seeds alone does not make neural training deterministic.

## Trainer settings

| Common field | Purpose |
| --- | --- |
| `n_iter` | Optimization steps per round |
| `max_iter` | Total optimization budget |
| `max_greedy_iter` | Limit for the adaptive sampling phase |
| `device` | Explicit PyTorch device, such as `cpu` or `cuda:0` |
| `normalize` | Normalize trajectories with training-data statistics |
| `noise_ratio` | Gaussian training noise scale relative to signal RMS |
| `profiler_epoch` | Selected profiling epoch, or `null` |

Trainer-specific settings live under `trainer.<TypeName>`. They include `lr`,
`gradient_clip`, `warmup_epochs`, rollout curricula, `n_rollouts`, and loss
weights/types. Trainer-owned losses include `recon`, `rollout`, and `IC_rollout`;
second-order trainers also use `chain_rule` and `consistency`. Use `MSE` or `MAE`
as supported by the schema.

With normalization enabled, first-order data use their global mean and standard
deviation. Higher-order data share the zeroth component's scale, and only the
zeroth component is centered. For displacement `D` and velocity `V`:

```text
D_normalized = (D - mean(D)) / std(D)
V_normalized = V / std(D)
```

This preserves the time-derivative relation (the time derivative of the 
normalized displacement is the normalized velocity). Noise is resampled from 
the clean training backup each round; initial frames remain exact. Trainers 
need to take special care to keep data, latent states, coefficients, and time 
grids on compatible devices and dtypes.

### Checkpoint eligibility

HLaSDI checkpoints the model that attained the lowest loss at an an epoch 
during which checkpointing was enabled. Note that HLaSDI only uses the loss 
to determine checkpointing eligibility; extra validation solutions are used 
for checkpoint selection.

All trainers include a "warmup" period at the start of each round of training,
during which checkpointing is disabled. 

Trainers which use rollout only enable checkpointing after every enabled 
rollout curriculum reaches its configured maximum and warmup is complete. 
We do this because the objective  function changes (and, more specifically, 
gets harder) as the rollout duration grows; delaying checkpointing prevents 
a short-horizon loss from setting an unfair best-loss threshold.

For an enabled rollout curriculum, the first eligible zero-based round offset 
is:

```text
ceil((maximum - initial) / increment) * update_frequency
```

Read the reported checkpoint schedule and adjust `n_iter` or the curriculum.

## Latent dynamics and workflow

Latent Dynamic models have their own loss functions. Latent-dynamics losses
belong in `latent_dynamics.loss_weights`, not the trainer's loss weights. 
Affine interpolatable models use `LD`, `coef`, and `stab`. CABLE/SOME use 
`LD`, `coef`, `diversity`, and `tail`.

Latent Dynamics models can be `Interpolatable`. `Interpolatable` models 
require an `interpolator` block. Current support is `type: GP` with `Matern` 
or `RBF` kernels. 

CABLE/SOME use global expert parameters and a gate network instead of 
per-parameter Gaussian process interpolation. Both models also use masking. 
When masking is enabled, `first_mask_step` and `mask_update_freq` count 
completed optimizer updates **within the current round**. The schedule resets 
each round; existing masks remain. `n_active` is a soft tail-mass target, not 
hard top-k selection of the right-hand side.

`workflow` contains `use_restart` and `restart_file`. It does not control the
separate evaluation CLI. See [Training](training.md) for restart paths and
[Library structure](library_structure.md) for coefficient ownership.
