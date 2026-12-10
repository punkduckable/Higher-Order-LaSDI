#!/bin/bash
#
# Run Higher-Order LaSDI with SLURM.
#
# Submit from the repository root:
#   sbatch scripts/launch/launch.slurm
#
# This job runs training, analyzes the saved artifact, archives Python logs,
# and converts scalar metrics to TensorBoard event files.
# Read documentation/launch.md before the first submission.
# Edit sections 1 and 2 for your machine and experiment.
#
# ==========================================================================
# 1. Scheduler settings
# ==========================================================================

# Keep scheduler directives before all executable shell statements.
# Adjust these defaults for your machine/partition/account as needed.
#
#SBATCH --job-name=HigherOrderLaSDI
#SBATCH --partition=pbatch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --account=iffmodel
#SBATCH --exclusive
#SBATCH --mail-type=all
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#
# Keep SLURM's own wrapper output separate from the Python stdout/stderr logs.
# The Python logs are written below and then moved into this run's output directory.
#SBATCH --output=slurm-%x.log
#SBATCH --error=slurm-%x.err

set -u

# ==========================================================================
# 2. User settings
# ==========================================================================

# Set these values before you submit the job.
# Name of the configuration file in ./configuration. Include the .yml extension.
Config="Telegraphers.yml"

# Absolute path to the repository. Leave empty for automatic path detection.
# Set this value if the scheduler copies this file to a temporary directory
# and the submission directory is not the repository root.
RepositoryRoot=""

# Directory containing YAML configuration files. Relative paths are interpreted
# relative to RepositoryRoot.
ConfigDir="configuration"

# Python log names. The job creates these files in the repository root.
# After analysis, it moves them to Outputs/<run_ID>/ if that directory exists.
# The scheduler log files stay in the scheduler's output location.
STDOUT_FILE="HLaSDI_${SLURM_JOB_ID:-manual}_stdout.txt"
STDERR_FILE="HLaSDI_${SLURM_JOB_ID:-manual}_stderr.txt"

# Livermore Computing (LC) compiler and MPI modules.
# Use the same modules that you used to build mpi4py and PyMFEM.
# On a machine without LC modules, set LoadLCModules to "false".
# This setting does not install Python packages or change the selected device.
LoadLCModules="true"
LCCompilerModule="intel-classic/2021.6.0"
LCMPIModule="mvapich2/2.3.7"


# ==========================================================================
# 3. Find the repository root
# ==========================================================================

# Resolve paths before you load modules or start Python.
# See documentation/launch.md for the path search order.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# SLURM can execute a copy of this script from a temporary directory.
# Search RepositoryRoot, HLASDI_REPO_ROOT, and SLURM_SUBMIT_DIR first.
# Then search the repository path relative to this script.
candidate_roots=()
if [[ -n "$RepositoryRoot" ]]; then
    candidate_roots+=("$RepositoryRoot")
fi
if [[ -n "${HLASDI_REPO_ROOT:-}" ]]; then
    candidate_roots+=("$HLASDI_REPO_ROOT")
fi
if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    candidate_roots+=("$SLURM_SUBMIT_DIR")
fi
# The parent of scripts/launch/ is scripts/. Its parent is the repository.
# Also accept SCRIPT_DIR when the user keeps a copy at the repository root.
candidate_roots+=("$SCRIPT_DIR/../.." "$SCRIPT_DIR")

REPO_ROOT=""
for candidate in "${candidate_roots[@]}"; do
    if [[ -f "${candidate}/scripts/training/run_experiment.py" ]]; then
        REPO_ROOT="$(cd "$candidate" && pwd)"
        break
    fi
done

if [[ -z "$REPO_ROOT" ]]; then
    echo "ERROR: could not find the Higher-Order-LaSDI repository root." >&2
    echo "Set RepositoryRoot in this script to the absolute repository path." >&2
    exit 2
fi

cd "$REPO_ROOT" || exit 1

# ==========================================================================
# 4. Load the compiler and MPI environment
# ==========================================================================

# Do not mix MPI implementations between installation and job execution.
if [[ "$LoadLCModules" == "true" ]]; then
    # Batch shells may not initialize the LC module command by default.
    if ! command -v module >/dev/null 2>&1; then
        # shellcheck disable=SC1091
        source /etc/profile || true
    fi

    if ! command -v module >/dev/null 2>&1; then
        echo "ERROR: environment modules are not available in this batch shell." >&2
        exit 2
    fi

    module --force purge
    module load StdEnv
    module load "$LCCompilerModule"
    module load "$LCMPIModule"

    # Suppress benign MVAPICH2 import warnings in batch logs.
    export MV2_USE_ALIGNED_ALLOC=1
    export MV2_USE_THREAD_WARNING=0
fi

# ==========================================================================
# 5. Check the configuration and Python environment
# ==========================================================================

# All Python commands use this interpreter. This job does not run uv sync.
PYTHON="${REPO_ROOT}/.venv/bin/python"

if [[ "$ConfigDir" == /* ]]; then
    CONFIG_PATH="$ConfigDir"
else
    CONFIG_PATH="${REPO_ROOT}/${ConfigDir}"
fi

if [[ ! "$Config" == *.yml ]]; then
    echo "ERROR: Config must include the .yml extension: ${Config}" >&2
    exit 2
fi

if [[ ! -d "$CONFIG_PATH" ]]; then
    echo "ERROR: configuration directory not found: ${CONFIG_PATH}" >&2
    echo "Set ConfigDir in this script to the directory containing YAML configurations." >&2
    exit 2
fi

CONFIG_FILE="${CONFIG_PATH}/${Config}"

if [[ "$Config" == */* || ! -f "$CONFIG_FILE" ]]; then
    echo "ERROR: Config must be a file in ${CONFIG_PATH}: ${Config}" >&2
    echo "Available configurations:" >&2
    find "$CONFIG_PATH" -maxdepth 1 -type f -name '*.yml' -printf '  %f\n' | sort >&2
    exit 2
fi

if [[ ! -x "$PYTHON" ]]; then
    echo "ERROR: Python environment not found at $PYTHON" >&2
    echo "Run 'uv sync --python 3.11 --extra viz' in the repository root before submission." >&2
    echo "For PyMFEM installation, see documentation/pymfem.md." >&2
    exit 2
fi

# Activate for subprocesses that inspect VIRTUAL_ENV/PATH, but invoke $PYTHON
# explicitly below so the batch job uses the same interpreter that was tested
# interactively.
# shellcheck disable=SC1091
source "${REPO_ROOT}/.venv/bin/activate"

# Check core package imports before training. PyMFEM is optional; the selected
# physics solver checks its own dependencies during workflow initialization.
if ! PYTHONPATH="${REPO_ROOT}/src" "$PYTHON" -c \
    'import sys; import HLaSDI.Initialize; print("Python:", sys.executable)'; then
    echo "ERROR: Python cannot import the HLaSDI workflow dependencies." >&2
    exit 2
fi

echo "Starting Higher-Order-LaSDI job at $(date)"
echo "Repository: ${REPO_ROOT}"
echo "Config:     ${CONFIG_FILE}"
echo "Python:     ${PYTHON}"
echo "Stdout:     ${STDOUT_FILE}"
echo "Stderr:     ${STDERR_FILE}"

# Use a non-interactive Matplotlib backend for batch jobs.
export MPLBACKEND=Agg

# ==========================================================================
# 6. Run training
# ==========================================================================

# Save the start time so analysis selects an artifact from this job only.
# Keep the exit code. Do not use "set -e": log archival must run after failure.
RUN_START_EPOCH="$(date +%s)"

echo "Launching training workflow (LaSDI) at $(date)"
"$PYTHON" scripts/training/run_experiment.py \
    --config "$CONFIG_FILE" > "$STDOUT_FILE" 2> "$STDERR_FILE"
workflow_status=$?

echo "Training workflow finished at $(date) with exit code ${workflow_status}"

# ==========================================================================
# 7. Find this run's output directory and run analysis
# ==========================================================================

# The Trainer reports its absolute output path in the Python logs.
# Use that path, not the newest directory from another job.
RUN_RESULTS_DIR="$(
    sed -n 's/^.*Results directory:[[:space:]]*//p' "$STDERR_FILE" "$STDOUT_FILE" 2>/dev/null | tail -n 1
)"
if [[ -n "$RUN_RESULTS_DIR" ]]; then
    echo "Run output directory: ${RUN_RESULTS_DIR}"
else
    echo "WARNING: could not determine run-specific output directory from workflow logs." >&2
fi

# Run analysis only after successful training and a new artifact.
# A missing artifact is an analysis failure, not a successful empty result.
ARTIFACT_FILE=""
analysis_status=0
if [[ "$workflow_status" -eq 0 ]]; then
    if [[ -n "$RUN_RESULTS_DIR" && -d "$RUN_RESULTS_DIR" ]]; then
        # Fetch the serialized experiment artifact from this run's output directory.
        ARTIFACT_FILE="$(
            "$PYTHON" -c 'from pathlib import Path; import sys
run_dir = Path(sys.argv[1])
start = float(sys.argv[2])
files = [p for p in run_dir.glob("*.npy") if p.is_file() and p.stat().st_mtime >= start]
print(max(files, key=lambda p: p.stat().st_mtime).resolve() if files else "")' "$RUN_RESULTS_DIR" "$RUN_START_EPOCH"
        )"
    fi

    if [[ -n "$ARTIFACT_FILE" && -f "$ARTIFACT_FILE" ]]; then
        echo "Launching analysis workflow at $(date)"
        echo "Artifact: ${ARTIFACT_FILE}"
        "$PYTHON" scripts/evaluation/analyze_experiment.py \
            --artifact "$ARTIFACT_FILE" >> "$STDOUT_FILE" 2>> "$STDERR_FILE"
        analysis_status=$?
        echo "Analysis workflow finished at $(date) with exit code ${analysis_status}"
    else
        echo "ERROR: training succeeded, but this run has no new experiment artifact." >&2
        echo "Check the Python logs and the run's Outputs directory." >&2
        analysis_status=2
    fi
else
    echo "Skipping analysis because training failed." >&2
fi

# ==========================================================================
# 8. Archive Python logs
# ==========================================================================

# Archive available logs even if training or analysis failed.
# Do not replace an existing destination file. If the output directory is
# unknown, leave the logs in the repository root for inspection.
echo "Archiving Python logs..."

ARCHIVE_DIR="$RUN_RESULTS_DIR"
if [[ -n "$ARCHIVE_DIR" && -d "$ARCHIVE_DIR" ]]; then
    for log_file in "$STDOUT_FILE" "$STDERR_FILE"; do
        if [[ -f "$log_file" ]]; then
            log_destination="${ARCHIVE_DIR}/$(basename "$log_file")"
            if [[ -e "$log_destination" ]]; then
                echo "WARNING: not moving ${log_file}; destination already exists: ${log_destination}" >&2
            else
                echo "MOVE ${log_file} -> ${log_destination}"
                mv "$log_file" "$log_destination"
            fi
        else
            echo "SKIP missing log file: ${log_file}"
        fi
    done

    # ======================================================================
    # 9. Convert scalar metrics to TensorBoard event files
    # ======================================================================

    # Conversion is optional. A conversion failure produces a warning only.
    # Event files stay in this run's tb_runs/ directory.
    METRICS_FILE="$(
        "$PYTHON" -c 'from pathlib import Path; import sys
run_dir = Path(sys.argv[1])
metrics_files = sorted(
    run_dir.glob("*_metrics.jsonl"),
    key=lambda path: path.stat().st_mtime,
)
print(metrics_files[-1].resolve() if metrics_files else "")' "$ARCHIVE_DIR"
    )"

    if [[ -n "$METRICS_FILE" && -f "$METRICS_FILE" ]]; then
        TB_LOGDIR="${ARCHIVE_DIR}/tb_runs"
        echo "Building TensorBoard files at $(date)"
        echo "Metrics: ${METRICS_FILE}"
        echo "Logdir:  ${TB_LOGDIR}"
        "$PYTHON" scripts/utilities/jsonl_to_tensorboard.py "$METRICS_FILE" --logdir "$TB_LOGDIR"
        tensorboard_status=$?
        if [[ "$tensorboard_status" -ne 0 ]]; then
            echo "WARNING: jsonl_to_tensorboard.py exited with code ${tensorboard_status}" >&2
        fi
    else
        echo "WARNING: no run *_metrics.jsonl file found for TensorBoard conversion." >&2
    fi
else
    echo "WARNING: could not determine run-specific output directory for log archival/TensorBoard conversion." >&2
fi

# ==========================================================================
# 10. Return the job status
# ==========================================================================

# Training failure takes priority. Otherwise, return the analysis status.
# TensorBoard conversion does not change the job status.
if [[ "$workflow_status" -ne 0 ]]; then
    exit "$workflow_status"
fi
exit "$analysis_status"
