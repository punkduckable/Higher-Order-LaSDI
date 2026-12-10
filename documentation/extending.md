# Development and extension

[Back to overview](../README.md)

## Read the interface before adding a subclass

HLaSDI uses component base classes to define interfaces for new implementations.
A subclass must implement the methods that other components call.
Use the [library structure guide](library_structure.md) to identify the component
that owns the new behavior. Start with the nearest existing implementation.
Keep numerical changes separate from script or documentation changes. Preserve
shape, dtype, device, normalization, and serialization requirements.

Avoid modifying the base class unless absolutely necessary.

## Integration checklist

1. Add the implementation in the relevant `src/HLaSDI/<Component>/` directory.
   Include type hints and docstrings. Define assumptions and units where needed.
2. Export the class from that directory's `__init__.py` if it is part of the
   package interface.
3. Add its settings and configuration type to
   [`Schemas.py`](../src/HLaSDI/Schemas.py). Use a literal `type` value and add the
   type to the corresponding discriminated union.
4. Update the configuration checks for component order and parameter names.
   The [validation instructions below](#update-component-validation) identify
   the dictionaries and trainer naming rule.
5. Import and register the implementation in
   [`Initialize.py`](../src/HLaSDI/Initialize.py). Adapt constructor dispatch when
   the new class needs different inputs.
6. Add a small YAML example and tests for configuration, behavior, and
   export/load round trips. Test restart behavior if the class owns state.
7. Update the relevant user guide, not the top-level README with implementation
   details.

Both steps are necessary: add the schema type to its union and add the class
to the relevant factory in `Initialize.py`. If you update only the factory,
configuration validation still rejects the new YAML type.

### Update component validation

`ExperimentConfig.validate_cross_section_consistency` in `Schemas.py` compares
the components selected by the YAML sections. For example, it rejects a
second-order physics model with a first-order encoder/decoder.

For a new physics, encoder/decoder, or latent-dynamics type, add its `type`
string and `n_IC` count to the corresponding dictionary:

- `_PHYSICS_N_IC`: physics types.
- `_ENCODER_DECODER_N_IC`: encoder/decoder types.
- `_LATENT_DYNAMICS_N_IC`: latent-dynamics types.

For example, a new second-order physics type named `MyWave` needs this entry
in `Schemas.py`:

```python
_PHYSICS_N_IC["MyWave"] = 2
```

If that solver requires parameters named `c` and `k`, also add:

```python
_EXPECTED_PHYSICS_PARAMETERS["MyWave"] = {"c", "k"}
```

That dictionary checks parameter names, not parameter values. Match the names
that the solver reads. Update any other model-specific check that applies to
the new implementation.

The validator does not read `n_IC` from a trainer instance. It assumes one
component when `trainer.type` starts with `First_Order`; otherwise it assumes
two components. For example, `First_Order_Custom` follows the first-order rule,
but `CustomFirstOrder` does not. Use the existing naming convention, or update
the validator to recognize the new name. Add a configuration test for that name.

### Example: register a sampler

For example, a new sampler configuration can follow this pattern:

```python
from typing import Literal

from pydantic import NonNegativeInt

from HLaSDI.Schemas import BaseSamplerConfig, ConfigBase


class MySamplerSettings(ConfigBase):
    """Settings for a custom training-parameter selection rule."""

    seed: NonNegativeInt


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
| Sampler | Implement `Sample(trainer) -> NextStep`; specify whether the sampler needs stochastic dynamics | `sampler_dict`; sampler schema union |
| Parameter space | Implement `initial_train_space()`; return distinct float64 testing rows in parameter-column order | `parameter_space_dict`; parameter-space schema union |
| Interpolator | Implement coefficient update, `mean`, `std`, and `sample` with native names/shapes | Interpolator schemas and dispatch in `InterpolatableLatentDynamics` |

### Physics and encoders

`initial_condition` returns `n_IC` NumPy arrays shaped like `Frame_Shape`.
`solve` returns a list of `n_IC` trajectory tensors and a one-dimensional time
tensor. The base class method `generate_solutions` calls `solve` for parameter
rows.

Encoders return tuples, even for one component. Decoder outputs must match the
physics frame shape. Let the base `Decode` combine stages rather than duplicating
its weights and activation logic.

### Latent dynamics

Use `InterpolatableLatentDynamics` for models that learn separate coefficient
sets at training parameters. Its interpolator supplies coefficient means or
posterior samples at other parameters. A posterior sample represents one
possible coefficient set under the fitted Gaussian process.
See [Library structure](library_structure.md) for details.

Use the base `LatentDynamics` for models that share trainable tensors across
all parameters, such as expert models. Shared tensors do not require the model
to use the same differential equation at every parameter value.

Keep data-based coefficient initialization separate from loss computation.
Return scalar losses with keys that exactly match the latent-dynamics weights.
Do not move latent-dynamics losses or coefficients into a trainer.

Implement a pointwise `RHS` method independently of integration. Strong-form
models compare the ODE right-hand side with time derivatives of the encoded
data. Weak-form models integrate the residual against test functions.
Strong and weak variants of the same model must evaluate the same ODE.

`simulate` must accept the full `time_domain` independently of the rollout
grid. Check gradients as well as trajectory values when using integration
inside training.

### Trainers and samplers

Use `_optimizer_parameters()` so newly added latent parameters reach the optimizer.
To record metrics during a step, use `_cache_metric`. At the end of the step,
call `_flush_metrics_cache`. This method combines scalar transfers to reduce
CPU/GPU synchronization. Use the base checkpoint helpers to preserve the
checkpoint schedule and saved state.

When profiling, call `profiler.step()` after round setup and after each epoch.

A sampler appends a new training parameter through `appendTrainSpace` and returns
`NextStep.RunSample` when training needs new data. Return `NextStep.Train` when no
candidate remains. The base `Generate_Training_Data` method generates missing
trajectories and initializes latent coefficients. Use a local seeded generator
for random choices. Save selection state for restart, or reconstruct it from
the saved parameter arrays and seed.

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
