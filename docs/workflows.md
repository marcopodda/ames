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

# Train a new self-contribution architecture
.venv/bin/ames-train model.mp_params.self_contribution=true

# Test a specific checkpoint and export all split predictions
.venv/bin/ames-eval trainer=cpu ckpt_path=/absolute/path/to/model.ckpt

# Optuna search; tuner config activates multirun mode
.venv/bin/ames-train tuner=optuna

# TensorBoard
.venv/bin/ames-train logger=tensorboard
.venv/bin/tensorboard --logdir logs
```

Use absolute checkpoint paths for reproducible commands.
`notebooks.runtime.load_best_checkpoint()` is an exploratory convenience that
selects the highest recorded validation score among regular training runs.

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
csv/             Lightning metrics and prediction CSV files
tensorboard/     event files when selected
train.log        training log
eval.log         evaluation log
```

## Evaluation lifecycle

`ames-eval` requires a checkpoint and performs, in order:

1. test evaluation;
2. capture of test metrics;
3. prediction over train, validation, and test;
4. CSV export to the evaluation run directory.

Prediction must not overwrite metrics or collapse duplicate SMILES.

## Notebook workflow

The maintained notebooks bootstrap the repository root onto `sys.path`, so IDE
kernels may use either the repository root or `notebooks/` as their working
directory. Launching from the repository root remains the clearest default:

```bash
export MPLCONFIGDIR=/tmp/matplotlib  # useful in restricted/headless systems
.venv/bin/jupyter lab
```

- `mol.ipynb`: molecule-level qualitative CAM dashboard and report.
- `dataset_metrics.ipynb`: batched dataset-wide summary.
- `explanation.py`: self-contained dashboard and PNG/SVG export.
- `dataset_analysis.py`: dataset evaluation and 16:9 dashboard.
- `report.py`: deterministic diagnostic Markdown.
- `runtime.py`: notebook-only checkpoint and batching conveniences.

Molecule exports use a fixed 8:9 canvas; dataset summaries use 16:9. Prefer SVG
for slides when raster text is blurry. Keep exports in `notebooks/exports/`,
which is ignored by Git.

## Validation ladder

Use the cheapest checks that cover the change, then expand:

```bash
.venv/bin/python -m compileall -q src notebooks
.venv/bin/ruff check src tests notebooks/*.py
.venv/bin/pytest
.venv/bin/ames-train --cfg job print_config=false
git diff --check
```

Additional checks by risk:

- data change: rebuild/load all three caches and inspect graph/mask shapes;
- model change: CPU forward/backward and one-epoch Lightning smoke test;
- CAM change: exact logit conservation and model-state restoration;
- config change: normal, CPU/GPU, TensorBoard, and Optuna composition;
- notebook/export change: inspect both notebook HTML and exported PNG/SVG.

Tests should use synthetic molecules and temporary data instead of mutating the
versioned raw splits.
