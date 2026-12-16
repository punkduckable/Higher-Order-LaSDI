# Higher-Order LaSDI

Higher-Order Latent Space Dynamics Identification (HLaSDI) provides components
to build, train, and evaluate reduced-order models (ROMs) for parameterized
full-order simulations. HLaSDI defines abstractions for the ROM workflow.
Each abstraction specifies the interface for one component.

A ROM in HLaSDI has two components:

- An [`EncoderDecoder`](src/HLaSDI/EncoderDecoder/EncoderDecoder.py) maps
  simulation data to and from a small latent space.
- A [`LatentDynamics`](src/HLaSDI/LatentDynamics/LatentDynamics.py) object
  defines ordinary differential equations (ODEs) in that space. These equations
  predict the time evolution of the encoded simulation data.

A [`Physics`](src/HLaSDI/Physics/Physics.py) object supplies the parameterized, 
full-order model (FOM) trajectories through a solver or stored data. A
[`ParameterSpace`](src/HLaSDI/ParameterSpace/ParameterSpace.py) object defines
the parameter values for testing and the initial training set.

A [`Trainer`](src/HLaSDI/Trainer/Trainer.py) trains the ROM for a specified
number of epochs. A [`Sampler`](src/HLaSDI/Sample/Sampler.py) then selects a
testing parameter to add to the training set. The physics object supplies its
trajectory, and the trainer starts the next round with the larger training set.
Once a normal round would end after `max_greedy_iter`, the trainer continues
that round to `max_iter` without new samples or rollout-curriculum resets.
See [Training scripts](documentation/training.md) for the sampling boundaries.

HLaSDI also provides [ODE solvers](src/HLaSDI/Utilities/),
[scalar metric tools](documentation/utilities.md), and
[evaluation and visualization tools](documentation/evaluation.md).

The Python package is `HLaSDI`; its source is in [`src/HLaSDI/`](src/HLaSDI/).

Use the guides below for commands and configuration. Use the linked source
files for class interfaces and implementation details.

## Start here

1. [Install the environment](documentation/installation.md).
2. Choose a configuration from [`configuration/`](configuration/) and read the
   [configuration guide](documentation/configuration.md).
3. [Run training](documentation/training.md), then
   [evaluate the saved model](documentation/evaluation.md).
   For a cluster job, use the [launch guide](documentation/launch.md).

## Documentation

| Task | Guide |
| --- | --- |
| Install Python dependencies | [Installation](documentation/installation.md) |
| Build optional finite-element solvers | [PyMFEM installation](documentation/pymfem.md) |
| Select components and training settings | [Configuration](documentation/configuration.md) |
| Run or restart an experiment | [Training scripts](documentation/training.md) |
| Submit SLURM or Flux jobs | [Launch scripts](documentation/launch.md) |
| Evaluate an experiment and generate figures | [Evaluation scripts](documentation/evaluation.md) |
| View metrics or count source lines | [Utility scripts](documentation/utilities.md) |
| Understand the library and use its Python interfaces | [Library structure](documentation/library_structure.md) |
| Add subclasses and run tests | [Development and extension](documentation/extending.md) |

The [`scripts/`](scripts/) directory groups scripts by task. Each script guide
lists inputs, outputs, and commands. Run guide commands from the repository
root unless the guide specifies another directory.
