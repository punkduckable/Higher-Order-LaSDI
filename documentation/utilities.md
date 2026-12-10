# Utility scripts

[Back to overview](../README.md)

## `scripts/utilities/jsonl_to_tensorboard.py`

Training writes metrics to JSON Lines (JSONL), not TensorBoard event files. 
This utility converts a completed metrics file to TensorBoard scalar events. 
It does not load the experiment artifact or rerun training.

Install the `viz` extra before conversion. For a manually built PyMFEM environment,
install this extra before the solver build; see [Installation](installation.md).

```bash
.venv/bin/python scripts/utilities/jsonl_to_tensorboard.py \
  "Outputs/<run_ID>/<physics_type>_metrics.jsonl"
.venv/bin/tensorboard --logdir Outputs --host 127.0.0.1 --port 6006
```

By default, event files go to `tb_runs/` beside the input metrics file.
Open TensorBoard through localhost or an SSH tunnel; do not expose it publicly.

| Argument | Meaning |
| --- | --- |
| `jsonl_path` | Required input metrics path |
| `--logdir PATH` | Set the output directory |
| `--run-name NAME` | Add a subdirectory under the output directory |
| `--totals-only` | Keep only tags that end in `/total` |
| `--param-names` | Deprecated; has no effect on the serialized tags |

Use separate output directories for different runs. Repeated conversion into
the same directory can create duplicate events.

### Metrics format

Each nonempty line must be a JSON object with `epoch` and a `metrics` list.
Each metric record contains one scalar name/value pair:

```json
{"epoch": 1, "metrics": [{"loss/recon/total": 0.123}, {"grad_norm/raw": 1.5}]}
```

The converter uses the serialized name as the TensorBoard tag and `epoch` as
the step. Values must be finite numbers. Common tags include reconstruction,
latent-dynamics, rollout, and coefficient losses; gradient norms; and phase
timings. Available tags depend on the components and enabled losses.

If TensorBoard cannot import `pkg_resources`, check that setuptools satisfies
the `viz` extra constraint (`>=70,<81`). An existing-environment repair is:

```bash
uv pip install 'setuptools>=70,<81'
```

## `scripts/utilities/count_source_lines.py`

Count physical lines in all `.py` files under `src/`, `scripts/`, and `Test/`:

```bash
.venv/bin/python scripts/utilities/count_source_lines.py
```

The script prints per-file counts, directory and subdirectory totals, and a
grand total. Counts include blank lines, comments, and docstrings. They exclude
notebooks, Markdown, YAML, and shell scripts. This is a source-size report,
not a count of executable statements. It needs only the Python standard library
and resolves paths from the script location, not the working directory.

Both utilities moved from `scripts/` into `scripts/utilities/`. Update saved
commands to use the new paths.
