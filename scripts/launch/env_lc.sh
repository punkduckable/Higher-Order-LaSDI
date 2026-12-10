#!/bin/bash
# Load a Livermore Computing (LC) environment into the current shell.
# Source this file; do not execute it as a child process.
# From the repository root: source scripts/launch/env_lc.sh
# See documentation/pymfem.md for installation and MPI checks.

# ==========================================================================
# 1. User settings
# ==========================================================================
# Use the same compiler and MPI modules as the PyMFEM build and batch jobs.
LCCompilerModule="intel-classic/2021.6.0"
LCMPIModule="mvapich2/2.3.7"

# ==========================================================================
# 2. Load the compiler and MPI environment
# ==========================================================================
module --force purge
module load StdEnv
module load "$LCCompilerModule"
module load "$LCMPIModule"

# Suppress the single-process MVAPICH2 import warnings.
export MV2_USE_ALIGNED_ALLOC=1
export MV2_USE_THREAD_WARNING=0

# ==========================================================================
# 3. Activate the project environment
# ==========================================================================
# Resolve .venv from this file, not from the current working directory.
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/.venv/bin/activate"
