# PyMFEM installation

[Back to overview](../README.md)

PyMFEM supplies the optional finite-element physics solvers. The project extra
installs build prerequisites, not the `mfem` package itself. This guide retains
the PyMFEM `v_4.7.0.1` build used by the library. It is not a promise of compatibility
with every compiler or cluster. Use Python 3.11 and one consistent MPI toolchain.

## 1. Create the environment

From the Higher-Order-LaSDI repository root:

```bash
uv sync --python 3.11 --extra pymfem --extra viz --extra dev
source .venv/bin/activate
python --version
uv pip install --upgrade pip wheel 'cython>=3.0' 'setuptools>=70,<81'
```

Check that `python --version` reports 3.11. Install all needed extras before
building the optional solver. PyMFEM's build imports pip internals, so pip must
exist inside this environment.

## 2. Select compiler and MPI modules

On LC systems where these modules exist:

```bash
module --force purge
module load StdEnv
module load intel-classic/2021.6.0
module load mvapich2/2.3.7
module list
which mpicc
mpicc -show
export MV2_USE_ALIGNED_ALLOC=1
export MV2_USE_THREAD_WARNING=0
```

Other systems can use OpenMPI or a different supported toolchain. Install MPI
and its development headers through the system package manager, or use the
cluster modules. Check the wrapper output with `mpicc -show` or
`mpicc --showme:link` as supported by your MPI implementation.

Do not mix OpenMPI, MVAPICH2, or an Anaconda MPI library. mpi4py and PyMFEM must
link to the same MPI installation that will be loaded at runtime.

## 3. Build mpi4py against the selected MPI

In the active project environment and the shell with the selected modules:

```bash
uv pip uninstall mpi4py
export MPICC="$(which mpicc)"
export MPI4PY_BUILD_MPICC="$MPICC"
export MPI4PY_BUILD_CONFIGURE=1
uv pip install --no-binary=mpi4py --no-build-isolation --no-cache mpi4py==4.0.3
python -c 'from mpi4py import MPI; print(MPI.Get_library_version())'
```

The source build avoids an incompatible prebuilt wheel. The import must exit
successfully and report the selected MPI implementation.

On Linux, inspect the extension's dynamic links if the import fails or reports
an unexpected MPI:

```bash
MPI_SO=$(python -c 'from pathlib import Path; import mpi4py; print(next(Path(mpi4py.__file__).parent.glob("MPI*.so")))')
readelf -d "$MPI_SO" | grep -E 'NEEDED.*libmpi|RPATH|RUNPATH'
ldd "$MPI_SO" | grep -E 'libmpi|mvapich|open-rte|open-pal|anaconda|not found'
```

`libmpi` must resolve to the chosen MPI installation. `not found` or an
unintended Anaconda path is a failure. Correct the loaded modules and rebuild
mpi4py before continuing.

## 4. Build PyMFEM

Keep the project `.venv` active. Clone PyMFEM beside this checkout:

```bash
cd ..
git clone https://github.com/mfem/PyMFEM.git
cd PyMFEM
git checkout v_4.7.0.1
sed -i 's/^cmake$/cmake==3.31.10/' requirements.txt
uv pip install -r requirements.txt
```

The cmake pin matches the project build prerequisite. Check that the active
interpreter is still the project's `.venv/bin/python`:

```bash
python -c 'import sys; import pip._internal.locations; print(sys.executable)'
```

For the LC Intel/MVAPICH2 toolchain:

```bash
python setup.py install -v --with-parallel --with-gslib \
  --CC=icc --CXX=icpc --MPICC=mpicc --MPICXX=mpicxx --with-lapack
```

For a GCC toolchain, select matching compiler names instead, for example
`--CC=gcc --CXX=g++ --MPICC=mpicc --MPICXX=mpic++`. Confirm that these MPI
wrappers belong to the toolchain selected in step 2.

Verify the build with the same interpreter and modules:

```bash
python -c 'import mfem; import mfem.par; print(mfem.__file__)'
```

If this import reports a missing `libHYPRE.so` or `libmetis.so`, check the shared
library search path. Source builds can place these libraries in the installed
`mfem/external/lib`, `mfem/external/lib64`, and `mfem/external/par/lib` directories.
Add the existing directories to `LD_LIBRARY_PATH` for the session and batch job,
or rebuild with correct runtime paths. Use libraries from this build, not an
unrelated solver installation.

## 5. Use the environment after installation

The `.venv` persists across logins. Loaded modules do not. Load the same compiler
and MPI modules in every interactive session and batch job. Edit and source
[`scripts/launch/env_lc.sh`](../scripts/launch/env_lc.sh) for interactive use;
match the module settings in the [batch scripts](launch.md).

Use `.venv/bin/python` or `uv run --no-sync python ...` after the manual build.
A normal sync can replace source-built mpi4py or remove untracked solver
packages. If you rebuild the environment, repeat the MPI and PyMFEM checks.

Return to the library root before using the commands in [Training](training.md).
