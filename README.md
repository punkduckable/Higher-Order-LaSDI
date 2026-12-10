# Higher-Order LaSDI

Higher-Order Latent Space Dynamics Identification (HLaSDI) is a modular library
for building, training, and evaluating reduced order models (ROMs) for 
parameterized full-order simulations. 

HLaSDI consists of a set of abstractions, each representing a piece of the ROM 
framework. A ROM in HLaSDI consists of two pieces: an Encoder/Decoder object, 
which maps simulation to and from a small patent space, and a set of Latent 
Dynamics, a parameterized family of Ordinary Differential Equations in the 
latent space that predicts the time-evolution of encoded simulation data. 

HLaSDI builds ROMs to solve parameterized families of full-order models (often 
PDEs), represented via a Physics object. The full order model has a set of 
allowed parameter values that are organized in a ParameterSpace. It assumes
the user begins with simulations for a subset of the values in that space, 
and has the ability to dynamically generate new ones. 

Trainers work iteratively: Beginning from an initial training set, they train 
for a prescribed number of epochs before using an adaptive Sampler to identify 
a testing parameter to add to the training set, before resuming training using 
a new, larger training set. 

HLaSDI contains abstractions for every step of this process, as well as 
supporting infrastructure to quickly solve ODEs, analyze scalar metrics 
collected during training, and visualize the predictions made by trained ROMs. 

The Python package is `HLaSDI`; its source is in [`src/HLaSDI/`](src/HLaSDI/).

All HLaSDI code is thoroughly documented. If you can't find an answer within 
these documents, check the source code; it should be fairly readable (both 
for a Human and an Agent).

## Start here

1. [Install the environment](documentation/installation.md).
2. Choose a configuration from [`examples/`](examples/) and read the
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

Scripts are grouped by task under [`scripts/`](scripts/). Each script guide
lists its inputs, outputs, and commands. Commands in these guides run from the
repository root unless stated otherwise.
