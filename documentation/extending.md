# Development and extension

[Back to overview](../README.md)

## Read the interface before adding a subclass

HLaSDI is designed to be extended, modified, and built upon. Each sub-component
defines a fairly general abstract base class contract that sub-classes must 
adhere to; other components only interact via this abstract contract. 

This means that it is easy to define and swap new sub-classes for each 
sub-component. If you want to add a new feature, use the 
[library structure guide](library_structure.md) to identify the sub-component 
that owns the new behavior. Start with the nearest existing implementation.
Keep numerical changes separate from script or documentation changes. Preserve 
shape, dtype, device, normalization, and serialization contracts.

Avoid modifying the base class unless absolutely necessary.

## Integration checklist

1. Add the implementation in the relevant `src/HLaSDI/<Component>/` directory.
   Include type hints and docstrings. Define assumptions and units where needed.
2. Export the class from that directory's `__init__.py` if it is part of the
   package interface.
3. Add its settings and configuration type to
   [`Schemas.py`](../src/HLaSDI/Schemas.py). Use a literal `type` value and add the
   type to the corresponding discriminated union.
4. Update the `n_IC` and parameter-name maps or cross-section validators when
   the new component requires them. The trainer order check currently recognizes
   names beginning with `First_Order`; adapt it if you choose another convention.
5. Import and register the implementation in
   [`Initialize.py`](../src/HLaSDI/Initialize.py). Adapt constructor dispatch when
   the new class needs different inputs.
6. Add a small YAML example and tests for configuration, behavior, and
   export/load round trips. Test restart behavior if the class owns state.
7. Update the relevant user guide, not the top-level README with implementation
   details.

Note that if you add a new schema, you must also register the new schema 
type and add the new class to the relevant factory in `Initialize.py`. Updating 
only the factory leaves the YAML type rejected by validation.

For example, a new sampler configuration can follow this pattern:

```python
from typing import Literal

from HLaSDI.Schemas import BaseSamplerConfig, ConfigBase


class MySamplerSettings(ConfigBase):
    """Settings for a custom training-parameter selection rule."""

    seed: int


class MySamplerConfig(BaseSamplerConfig):
    """Select the custom sampler and its settings."""

    type: Literal["MySampler"]
    MySampler: MySamplerSettings
```

Add these definitions to `Schemas.py` and include `MySamplerConfig` in
`SamplerConfig`. Once the implementation exists, add its import and factory
entry in `Initialize.py`:

```python
from HLaSDI.Sample.MySampler import MySampler

sampler_dict["MySampler"] = MySampler
```

Use an explicit settings block in YAML:

```yaml
sampler:
  type: MySampler
  MySampler:
    seed: 1234
```

This is an integration pattern, not an implemented selection algorithm.

## Requirements by component

| Component | Required implementation work | Factory integration |
| --- | --- | --- |
| Physics | Set spatial metadata, `Frame_Shape`, and `n_IC`; implement `initial_condition(param)` and `solve(param)`; serialize extra solver state | `physics_dict`; check `Initialize_Physics` dispatch |
| Encoder/decoder | Implement `Encode` and `Eval_Decoder`; preserve stage weights and active flags; export/load architecture and weights | `encoder_decoder_dict`, `encoder_decoder_load_dict`, and `Initialize_Encoder_Decoder` |
| Latent dynamics | Implement coefficient initialization, `parameters`, device movement, `compute_losses`, `RHS`, `simulate`, and state export/load | `ld_dict`; constructor dispatch in `Initialize_Trainer` |
| Trainer | Implement `Iterate(start_iter, end_iter, profiler)` and round loss logic; use base state and checkpoint helpers | `trainer_dict`; trainer schemas and order validation |
| Sampler | Implement `Sample(trainer) -> NextStep`; declare whether stochastic dynamics are required | `sampler_dict`; sampler schema union |
| Parameter space | Implement `initial_train_space()`; return distinct float64 testing rows in parameter-column order | `parameter_space_dict`; parameter-space schema union |
| Interpolator | Implement coefficient update, `mean`, `std`, and `sample` with native names/shapes | Interpolator schemas and dispatch in `InterpolatableLatentDynamics` |

### Physics and encoders

`initial_condition` returns `n_IC` NumPy arrays shaped like `Frame_Shape`.
`solve` returns a list of `n_IC` trajectory tensors and a one-dimensional time
tensor. The base class ethod `generate_solutions` calls `solve` for parameter 
rows.

Encoders return tuples, even for one component. Decoder outputs must match the
physics frame shape. Let the base `Decode` combine stages rather than duplicating
its weights and activation logic.

### Latent dynamics

Latent Dynamics models in HLaSDI can be `Interpolatable` or not. An 
`Interpolatable` latent dynamics model is only defined at the training points.
During test time, it uses posterior sampling to estimate the latent dynamics 
at testing points. On the other hands, non-Interpolatable latent dynamics use a 
single, global set of latent dynamics for all parameter combinations, 

If your latent dynamics model learns per-parameter coefficients, it is probably 
`Interpolatable`. `Interpolatable` Latent Dynamics models must be paired with 
an Interpoaltor. See [`library_structure`](library_structure.md) for details.

Use the base `LatentDynamics` for global parameterizations such as expert 
models. Keep data-based coefficient initialization separate from loss 
computation. Return scalar losses with keys exactly matching the LD weights. 
Do not move LD-owned losses or coefficients into a trainer.

Latent Dynamics models must have a distinct method for evaluating the pointwise 
`RHS` independently from integration. 

Latent Dynamics models can also be `strong` or `weak`. The former encodes the 
latent dynamics via its strong form (generally, this means the LD loss is the 
difference between the left and right hand side of the latent ODE, evaluated 
on the encoded data, with time derivatives computed via finite difference) 
while the latter does so using the ODe's weak formulation. Strong and weak 
variants of the same model must evaluate the same ODE. 

`simulate` must accept  the full `time_domain` independently of the rollout 
grid. Check gradients as well as trajectory values when using integration
inside training.

### Trainers and samplers

Use `_optimizer_parameters()` so newly added latent parameters reach the optimizer.
To record metrics during a step, use `_cache_metric`. At the end of the step, use 
`_flush_metrics_cache` (this limits the number of CPU/GPU syncs, speeding up 
each epoch). 

When profiling, call `profiler.step()` after round setup and after each epoch.

A sampler appends a new training parameter through `appendTrainSpace` and returns
`NextStep.RunSample` when new data are needed. Return `NextStep.Train` when no
candidate remains. The base class' `Generate_Training_Data` generates missing data 
and initializes the latent state needed by training. Use a local seeded generator
for random choices. State must survive restart, or be reproducible from the saved
parameter arrays and seed.

## Tests

```bash
uv sync --python 3.11 --extra dev
PYTHONPATH=src .venv/bin/python -m pytest -q Test
```

In a manually built PyMFEM environment, do not resync just to run tests.
Install the `dev` extra before the solver build, then use the interpreter directly.

Prefer small CPU tests with fixed inputs. Specify floating-point tolerances.
For numerical methods, compare against an analytic solution or an independent
reference. Add dtype/device cases and gradient checks when relevant. CUDA kernels
and coefficient sampling can require separate determinism checks.

Check script and documentation routing without training:

```bash
python3 -m unittest discover -s Test -p test_documentation.py
PYTHONPATH=src .venv/bin/python -m pytest -q \
  Test/test_script_layout.py Test/test_run_outputs.py \
  Test/test_parameter_space_integration.py
```