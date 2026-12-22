# Workflows and file placement

## Environment

```bash
uv sync
.venv/bin/python --version
```

No `.env` is required. `ames.settings` exports absolute defaults before Hydra
composition:

```text
PROJECT_ROOT=<checkout>
DATA_DIR=<checkout>/data
CONFIG_DIR=<checkout>/config
LOG_DIR=<checkout>/logs
```

Environment overrides should be absolute. `DATA_DIR` is the parent of the
`ames/` dataset directory.

## Common commands

```bash
# Inspect composition without running
.venv/bin/ames-train --cfg job print_config=false

# Default portable training
.venv/bin/ames-train

# Cheap smoke run
.venv/bin/ames-train trainer=cpu trainer.max_epochs=1 logger=null print_config=false

# Explicit CUDA mixed precision
.venv/bin/ames-train trainer=gpu

# Paper model, one seed
.venv/bin/ames-train +experiment=paper seed=1234

# Every paper experiment end to end (needs ../gxai-eval)
scripts/run_experiments.sh

# Test a specific checkpoint
.venv/bin/ames-eval trainer=cpu ckpt_path=/absolute/path/to/model.ckpt

# Reproducible reports, predictions, and CAM values for one split
.venv/bin/ames-analyze ckpt_path=/absolute/path/to/model.ckpt partition=test

# Post-hoc attributions, then the paper analyses, for the same checkpoint
.venv/bin/ames-attribute ckpt_path=/absolute/path/to/model.ckpt
.venv/bin/ames-paper-analysis ckpt_path=/absolute/path/to/model.ckpt

# Optuna search; tuner config activates multirun mode
.venv/bin/ames-train tuner=optuna

# TensorBoard
.venv/bin/ames-train logger=tensorboard
.venv/bin/tensorboard --logdir logs
```

Use absolute checkpoint paths for reproducible commands. Maintained notebooks
read completed runs with `ames.analysis.artifacts.load_analysis_run()` and do
not select checkpoints or evaluate datasets. Pass the training datetime plus
partition (for example, `paper-7-test`) to pin a notebook to one
run; omitting it selects the latest complete analysis made with the current
preprocessing. Older runs raise an error unless `allow_stale=True`.

`ames-analyze` deliberately has no automatic checkpoint selection. It writes
human-readable tables, per-class values, row-aligned predictions, packed CAM
values, molecule-level explanation metrics, classification errors, overview
timing, and checkpoint/data provenance beneath
`${paths.output_dir}`. The output directory reuses the checkpoint's training
datetime and appends the analyzed partition; multirun trials retain their trial
number. There is no evaluation cache. For validation and test it flags
stereoisomers of training molecules and adds no-overlap tables
(`per_class_no_train_stereo_overlap.csv` and extra report sections).

## Hydra path semantics

Hydra is explicitly configured with `job.chdir: false`.

| Path | Meaning |
|---|---|
| `settings.PROJECT_ROOT`, `paths.root_dir` | stable source checkout |
| `HydraConfig.runtime.cwd`, `paths.work_dir` | launch directory |
| `os.getcwd()` | launch directory; Hydra does not change it |
| `HydraConfig.runtime.output_dir`, `paths.output_dir` | current job artifact directory |
| `settings.LOG_DIR`, `paths.log_dir` | parent of all run and sweep directories |

Run layouts:

```text
logs/train/runs/<timestamp>/
logs/eval/runs/<timestamp>/
logs/analyze/runs/<training-run-name>-<partition>/
logs/train/multiruns/<timestamp>/<trial>/
```

Generated job artifacts belong under `paths.output_dir`, never an unqualified
relative path. Repository resources belong under `paths.root_dir`; data belongs
under `paths.data_dir`. A relative path supplied at the CLI resolves against
the launch directory.

Expected job artifacts include:

```text
.hydra/          composed config and overrides
checkpoints/     best and last checkpoints
csv/             Lightning metric CSV files
tensorboard/     event files when selected
train.log        training log
eval.log         evaluation log
```

## Evaluation lifecycle

`ames-eval` requires a checkpoint, evaluates it on the test split, and captures
the test metrics. It does not export predictions. `ames-analyze` owns prediction
and CAM export because those artifacts describe the same selected split as its
classification and explanation reports. Duplicate SMILES remain separate,
row-aligned entries.

## Notebook workflow

The maintained notebooks bootstrap the repository root onto `sys.path`, so IDE
kernels may use either the repository root or `notebooks/` as their working
directory. Launching from the repository root remains the clearest default:

```bash
export MPLCONFIGDIR=/tmp/matplotlib  # useful in restricted/headless systems
.venv/bin/jupyter lab
```

- `molecule_explanation.ipynb`: molecule-level qualitative CAM dashboard and report.
- `dataset_results.ipynb`: persisted dataset-wide summary.
- `classification_diagnostics.ipynb`: errors, calibration, threshold, and label
  co-occurrence diagnostics.
- `explanation_diagnostics.ipynb`: CAM/SMARTS agreement, audit candidates,
  concentration, signed evidence, and conservation.
- `run_comparison.ipynb`: aligned classification and CAM stability across runs.
- `ames.analysis.visualization`: self-contained dashboard and PNG/SVG export;
  molecule views place positive CAM evidence beside the RDKit SMARTS atom
  reference when a mask is supplied.
- `ames.analysis.dataset`: dataset evaluation and plain `tabulate` reports.
- `ames.analysis.report`: deterministic diagnostic Markdown.
- `ames.analysis.runtime`: checkpoint and batching conveniences.

Molecule exports use a fixed 8:9 canvas. Dataset results are standard text
tables and are not rendered through HTML or a browser. Keep molecule exports in
`notebooks/exports/`, which is ignored by Git.

Dataset evaluation defaults to batch size 512 and selects CUDA automatically
when available. Notebooks read completed run artifacts and never run
inference.

## Validation ladder

Use the cheapest checks that cover the change, then expand:

```bash
.venv/bin/python -m compileall -q src
.venv/bin/ruff check src tests
.venv/bin/pytest
.venv/bin/ames-train --cfg job print_config=false
git diff --check
```

Additional checks by risk:

- data change: rebuild/load all three caches and inspect graph/mask shapes;
- model change: CPU forward/backward and one-epoch Lightning smoke test;
- CAM change: exact logit conservation and model-state restoration;
- config change: normal, CPU/GPU, TensorBoard, and Optuna composition;
- molecule-dashboard/export change: inspect notebook HTML and exported PNG/SVG;
- dataset-report change: inspect the tabulated text and averaging notes.

Tests should use synthetic molecules and temporary data instead of mutating the
versioned raw splits.
