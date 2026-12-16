# Configuration

[Back to overview](../README.md)

## Start with an example

Every configuration file requires eight sections:

- `precision`: Sets NVIDIA TF32 permissions for float32 matrix products and convolutions.
- `trainer`: Sets the optimization budget, round length, and trainer loss weights.
- `workflow`: Selects a new run or a restart from a saved experiment.
- `sampler`: Selects new training parameters after each training round.
- `parameter_space`: Defines parameter names, testing values, and initial
  training parameters.
- `EncoderDecoder`: Defines the neural networks that map between full-order
  and latent spaces.
- `latent_dynamics`: Defines the differential equations in the latent space.
- `physics`: Defines the full-order model that supplies training trajectories.

To create a configuration, copy and modify a YAML file from
[`configuration/`](../configuration/). This approach helps you include all required fields.
Names are case-sensitive, including `EncoderDecoder`.

[`Schemas.py`](../src/HLaSDI/Schemas.py) defines the accepted fields and validates
cross-component constraints. It rejects unknown fields. A `type` usually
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

## Precision settings

Supply both boolean fields in a top-level `precision` section. There are no
defaults. All shipped examples disable TF32:

```yaml
precision:
  cuda_matmul_allow_tf32: false
  cudnn_allow_tf32: false
```

`cuda_matmul_allow_tf32` permits TensorFloat-32 (TF32) arithmetic in eligible
NVIDIA CUDA float32 matrix products, including neural-network linear layers.
`cudnn_allow_tf32` permits TF32 in eligible cuDNN float32 convolutions. TF32
reduces multiplication input precision and uses float32 accumulation. Tensor
storage remains float32; these settings do not enable BF16 or FP16 autocast.
Set both fields to `false` when full FP32 arithmetic is required for these
operations. Enabling TF32 can change losses, gradients, and long-horizon rollout
errors.

The shared experiment initializer applies these process-wide flags before model
execution for new training runs, restarts, and saved-artifact analysis. Analysis
uses the saved experiment's precision section. The flags affect eligible CUDA
operations only; CPU execution does not use TF32. Multiple experiments in one
process share the flags, so the most recent initialization determines them.
Do not also set `torch.set_float32_matmul_precision`: it overlaps with the CUDA
matrix-product flag. Startup logs report the backend flags and the corresponding
float32 matrix-product precision setting. These logs do not prove which kernels run.
External `NVIDIA_TF32_OVERRIDE` and `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE` settings can
override the requested behavior; initialization warns when either is present.

On AMD ROCm, CPU-only, and MPS builds, these NVIDIA controls are not applicable.
Initialization leaves backend flags unchanged and logs this status. If either
field is `true`, it also logs a warning. 

## Choose compatible components

`n_IC` is the number of state components needed for an initial condition.
First-order systems use one component. Second-order systems use state and first
time derivative. Each `Physics`, `EncoderDecoder`, `LatentDynamics`, and
`Trainer` subclass specifies this count. All four components must agree.

HLaSDI includes these trainers, encoder/decoders, and latent-dynamics models:

| Component | First order (`n_IC = 1`) | Second order (`n_IC = 2`) |
| --- | --- | --- |
| Encoder/decoder | `ae`, `autoencoder`, or a `cnn_3d` alias | `pair`, `autoencoder_pair` |
| Strong trainer | `First_Order_Rollout` | `Second_Order_Rollout` |
| Weak trainer | `First_Order_Weak` | `Second_Order_Weak` |
| Interpolatable dynamics | `sindy`, `switch`, and `_w` variants | `spring`, `spring_w` |
| Global expert dynamics | `cable`, `cable_w` | `some`, `some_w` |

Weak trainers require a weak-form latent-dynamics type ending in `_w`.
Weak form changes the training residual, not the
simulated differential equation. Switching SINDy requires a physics object
with `switch_time`; currently this is `Thermal`.

The configurations include Explicit, Burgers, Burgers2D, Thermal, Advection,
WaveEquation, KleinGordon, Telegraphers, and NonlinearElasticity. Check each
file's actual `physics.type`: a file name does not define the component order.
See [Installation](installation.md) for external data and solver requirements.

### MFEM mesh refinement

MFEM divides each mesh element into smaller elements during uniform refinement.
In these two-dimensional examples, each round produces four times as many elements
and reduces their characteristic size by about half. More refinement increases
solver memory use and run time, but can also improve the accuracy of the final 
solve. It does not change the number of observation positions or the shape of the 
trajectories sent to the encoder.

Set the refinement counts explicitly under `physics.<TypeName>`:

| Physics model | Required refinement settings | Shipped values |
| --- | --- | --- |
| `Telegraphers` | `ref_levels` | 4 |
| `KleinGordon` | `ref_levels` | 3 |
| `WaveEquation` | `ref_levels` | 2 |
| `Advection` | `ser_ref_levels`, `par_ref_levels` | 2, 1 |
| `NonlinearElasticity` | `ser_ref_levels`, `par_ref_levels` | 2, 0 |

`ref_levels` counts refinements of the input mesh. For partitioned models,
`ser_ref_levels` counts rounds before the mesh is divided among MPI ranks, and
`par_ref_levels` counts rounds after partitioning. Every count must be a
nonnegative integer; zero skips that stage. The schemas provide no defaults.
Both initialization and trajectory solves use these settings.

For example, this section adds one round to the previous Telegrapher mesh:

```yaml
physics:
  type: Telegraphers
  Telegraphers:
    ref_levels: 4
    n_t: 501
    t_max: 5.0
    uniform_t_grid: false
```

Use a new run to generate trajectories on a finer mesh; changing these settings
does not refine trajectories already stored in a checkpoint. For explicit time
integrators, a finer mesh can require a smaller time step for stability.

## Parameter space and sampling

Define each parameter and its possible testing values. HLaSDI forms the testing
grid from their Cartesian product: every combination of one value per parameter.

Each parameter axis uses `test_space_type: uniform`, `list`, or `file`.
Values must be finite, strictly increasing, and distinct at `rtol=1e-12`,
`atol=1e-14`. HLaSDI does not sort axes or remove duplicate values.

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
  `random: {n_points: 4, seed: 1234}`. Supply both fields. The selector does not
  choose a row twice and does not guarantee boundary coverage.

`sampler.type` selects the rule for adding parameters after training rounds:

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
| `n_iter` | Normal round length during greedy sampling; the final round can be longer |
| `max_iter` | Total optimization budget |
| `max_greedy_iter` | Inclusive global sampling limit; a round that would end after it continues to `max_iter` |
| `device` | Explicit PyTorch device, such as `cpu` or `cuda:0` |
| `normalize` | Normalize trajectories with training-data statistics |
| `noise_ratio` | Gaussian training noise scale relative to signal RMS |
| `profiler_epoch` | Selected profiling epoch, or `null` |

Sampling occurs only at round boundaries and only before `max_iter`. A boundary
equal to `max_greedy_iter` permits one last sample. The next round runs to
`max_iter` without intermediate optimizer, warmup, or rollout-curriculum resets.
The cutoff does not need to be a multiple of `n_iter`; it does not create a new
sampling boundary. See [Training scripts](training.md) for an example.

Trainer-specific settings live under `trainer.<TypeName>`. They include `lr`,
`gradient_clip`, `warmup_epochs`, rollout curricula, `n_rollouts`, and loss
weights/types. Trainer-owned losses include `recon`, `rollout`, and `IC_rollout`;
second-order trainers also use `chain_rule` and `consistency`. Use `MSE` or `MAE`
as supported by the schema.

With normalization enabled, first-order data use their global mean and standard
deviation. For higher-order data, the trainer uses the zeroth component's scale
for all components. It centers only the zeroth component.
For displacement `D` and velocity `V`:

```text
D_normalized = (D - mean(D)) / std(D)
V_normalized = V / std(D)
```

This preserves the time-derivative relation: the derivative of normalized
displacement equals normalized velocity. Each round, the trainer adds new noise
to a clean training-data copy. It keeps the initial frames unchanged.
Keep data, latent states, coefficients, and time grids on compatible devices
and dtypes.

### Checkpoint eligibility

Built-in rollout trainers first determine which epochs can produce checkpoints.
An epoch qualifies after learning-rate warmup and after every enabled rollout
curriculum reaches its maximum duration. Among qualifying epochs, the trainer
selects the model with the lowest total training loss. It does not use extra
validation solutions for this selection.

A rollout curriculum increases the prediction duration during training.
Longer predictions change the objective and usually make optimization harder.
The checkpoint rule prevents an early short-duration loss from setting an
unfair best-loss threshold.

For an enabled, growing rollout curriculum, its first eligible zero-based round
offset is:

```text
ceil((maximum - initial) / increment) * update_frequency
```

The checkpoint window starts at the largest curriculum offset or `warmup_epochs`.
A loss with zero weight does not delay checkpointing. Each round must contain
at least one qualifying epoch; otherwise the trainer raises `ValueError` before
optimization. Read the reported schedule and adjust `n_iter` or the curriculum.

## Latent dynamics and workflow

Latent-dynamics models own their loss functions. Put their weights in
`latent_dynamics.loss_weights`, not the trainer's loss weights.

| Model family, including weak variants | Required loss keys |
| --- | --- |
| SINDy, DampedSpring, SwitchSINDy | `LD`, `coef`, `stab` |
| CABLE | `LD`, `coef`, `diversity`, `tail` |
| SOME | `LD`, `coef`, `diversity/D`, `diversity/V`, `tail/D`, `tail/V` |

Interpolatable models require an `interpolator` block. Current support is
`type: GP` with `Matern` or `RBF` kernels.

CABLE and SOME use global expert parameters and gate networks instead of
per-parameter Gaussian process interpolation. Both models support optional
coefficient masking. With masking enabled, `first_mask_step` and
`mask_update_freq` count completed optimizer updates **within the current round**.
The schedule resets each round; existing masks remain.
In the extended final round, the counter continues past `n_iter` without a
reset. Mask updates therefore continue at their configured frequency.
A `first_mask_step` at or above `n_iter` can be reached in the final round even
if no normal round reached it.

CABLE uses `n_active` as a soft target for the number of experts that carry
most gate weight. SOME uses separate `n_active_D` and `n_active_V` targets.
These targets do not restrict the right-hand side to a fixed number of experts.

`workflow` contains `use_restart` and `restart_file`. It does not control the
separate evaluation CLI. See [Training](training.md) for restart paths and
[Library structure](library_structure.md) for coefficient ownership.
