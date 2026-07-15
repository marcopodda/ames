# AMES functional-group GNN

This project trains a graph neural network on the AMES dataset to predict ten
functional-group labels and evaluate node-level class activation maps (CAMs)
against SMARTS-derived atom masks.

Maintainers and returning contributors should use [docs/README.md](docs/README.md)
as the index for architecture, workflow, methodology, and decision context.

The stack is Python 3.13, PyTorch, PyTorch Geometric, Lightning, Hydra, RDKit,
TorchMetrics, and scikit-learn. Training works on CPU or CUDA; the default
trainer selects an available accelerator automatically.

## Installation

Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/), clone
the repository, and run from its root:

```bash
uv sync
```

Use the executables in the generated environment directly:

```bash
.venv/bin/ames-train --cfg job
.venv/bin/pytest
```

Activating `.venv` is optional:

```bash
source .venv/bin/activate
```

## Data layout

By default, the project reads:

```text
data/ames/raw/
  train.csv
  validation.csv
  test.csv
```

Each CSV must have exactly these ordered columns:

```text
smiles,halide,amine,carboxylic_esters,ketone,ether,
carboxylic_acid,arene,carboxylic_amides,nitro,hydroxyl
```

Targets must be complete binary values. The class order is a shared contract
between the CSV files, model outputs, prediction files, SMARTS masks,
explanation metrics, and plot colours.

Processed PyG datasets are generated under `data/ames/processed/`. They are
cached and ignored by Git. PyG does not detect preprocessing-code or SMARTS
changes automatically: after changing graph features, masks, SMARTS patterns,
or the CSV schema, increment `MolDataset.CACHE_VERSION` in
`src/ames/datamodule/dataset.py` and rebuild the caches.

### Optional path overrides

No `.env` file is required. Local defaults are supplied by `ames.settings`:

- `PROJECT_ROOT`: this checkout;
- `DATA_DIR`: `<PROJECT_ROOT>/data`;
- `CONFIG_DIR`: `<PROJECT_ROOT>/config`;
- `LOG_DIR`: `<PROJECT_ROOT>/logs`.

Override them with absolute environment paths when needed. `DATA_DIR` is the
parent of the `ames/` directory:

```bash
export DATA_DIR=/absolute/path/to/data
export LOG_DIR=/absolute/path/to/logs
```

Relative overrides are resolved against the directory from which Python is
launched, so absolute paths are safer.

## Training

Run the default configuration:

```bash
.venv/bin/ames-train
```

The defaults use CSV logging, seed `1234`, automatic accelerator selection, a
maximum of 30 epochs, checkpointing, early stopping, and a plateau scheduler.
Checkpointing, early stopping, and tuning monitor current macro `val/f1`; the
learning-rate scheduler monitors the smoother epoch-level `val/loss`.

The initial message-passing layer can optionally retain each atom's own
projected features through a residual contribution. It is disabled by default
to preserve compatibility with existing checkpoints and reported results. To
study whether atom-centered representations improve CAM localization, train a
new model with:

```bash
.venv/bin/ames-train model.mp_params.self_contribution=true
```

Do not enable this option when loading an old checkpoint and presenting its
previously reported results.

Useful overrides:

```bash
# Require CPU
.venv/bin/ames-train trainer=cpu

# Require one CUDA device with mixed precision
.venv/bin/ames-train trainer=gpu

# Short smoke run without a logger
.venv/bin/ames-train trainer=cpu trainer.max_epochs=1 logger=null print_config=false

# Test the best checkpoint after training
.venv/bin/ames-train test=true

# Resume from a checkpoint
.venv/bin/ames-train ckpt_path=/absolute/path/to/last.ckpt
```

Hydra overrides use `key=value` syntax. Inspect the fully composed job without
running it:

```bash
.venv/bin/ames-train --cfg job
```

### TensorBoard

Select the TensorBoard logger explicitly:

```bash
.venv/bin/ames-train logger=tensorboard
.venv/bin/tensorboard --logdir logs
```

CSV remains the default because it is lightweight and easy to inspect.

### Hyperparameter optimization

The Optuna configuration performs 20 trials, maximizing macro `val/f1` while
searching embedding width and learning rate. Learning rate is sampled on a log
scale.

```bash
.venv/bin/ames-train tuner=optuna
```

Use `trainer=gpu` to require CUDA for every trial. The tuner config activates
Hydra multirun mode itself; do not add `-m` when also using `--cfg` for config
inspection.

## Evaluation

Evaluation requires an explicit checkpoint:

```bash
.venv/bin/ames-eval ckpt_path=/absolute/path/to/epoch_012.ckpt
```

This command evaluates the checkpoint on the test split. Prediction and CAM
exports belong to `ames-analyze`, which operates on one explicitly selected
partition. Use an absolute checkpoint path to avoid ambiguity about the launch
directory.

## Run directories and Hydra paths

Outputs are created under:

```text
logs/train/runs/YYYY-MM-DD_HH-MM-SS/
logs/eval/runs/YYYY-MM-DD_HH-MM-SS/
logs/analyze/runs/<training-run-name>/
logs/train/multiruns/YYYY-MM-DD_HH-MM-SS/<trial>/
logs/analysis-cache/<partition>.json
```

Each job directory may contain:

```text
.hydra/                 composed Hydra configuration
checkpoints/            best and last Lightning checkpoints
csv/                    Lightning metric CSV files
tensorboard/            TensorBoard events when selected
classification.txt      analysis classification report
explanation.txt         analysis explanation report
per_class.csv           analysis values by functional group
<partition>_predictions.csv
                        row-aligned binary predictions from analysis
predictions.parquet     targets, logits, probabilities, and decisions
cam_values.npz          packed atom-by-class CAM values from analysis
explanation_metrics.csv molecule-by-class plausibility observations
errors.csv              false-positive and false-negative cases
overview.json           analysis summary and timing
provenance.json         checkpoint, data, policy, and software identity
train.log, eval.log,
or analyze.log          job log
```

Hydra is explicitly configured with `hydra.job.chdir: false`:

- `paths.output_dir` and `hydra.runtime.output_dir` identify the current run
  directory and are where generated run artifacts belong;
- `paths.root_dir` identifies the source checkout;
- `paths.work_dir` and `hydra.runtime.cwd` identify the directory from which the
  command was launched;
- a bare relative path is resolved against the launch directory, not the run
  directory.

This distinction matters when launching commands outside the repository root.
Prefer absolute user-supplied paths and never assume the process working
directory is the Hydra output directory.

## Metrics: interpretation matters

This is a multilabel classifier. At the fixed inclusive threshold of 0.5
(`logit >= 0`), the project reports macro accuracy, F1, precision, and recall.
Macro AUROC and average precision are ranking metrics calculated from raw model
logits, not thresholded predictions.

Consequently, high AUROC can coexist with low F1, precision, recall, or
Jaccard: the model may rank positive atoms or labels correctly while the fixed
decision boundary or top-k selection produces poor binary overlap. Accuracy can
also look optimistic when labels are sparse, which is why macro F1 and the
per-class results should be inspected alongside it.

Explanation plausibility compares CAM importances with SMARTS-derived atom
masks:

- atom importances exclude the class-level output bias by default; use
  `cam(..., distribute_bias=True)` only to reproduce the legacy uniform bias
  allocation;
- ROC-AUC and average precision use raw CAM values; they are not min-max
  normalized;
- hard-mask metrics select exactly as many atoms as are positive in the
  reference mask unless `top_k` is supplied;
- a class with no positive reference atoms has no explanation task and returns
  undefined (`NaN`) plausibility metrics;
- low SMARTS coverage often indicates an incomplete or inconsistent SMARTS
  annotation rather than a poor model explanation.

The known amine and nitro cases deserve particular care: SMARTS representation,
implicit atoms, charge/resonance forms, and the dataset label definition may not
describe the same chemical boundary. Treat diagnostic reports as prompts for a
SMARTS audit, not automatic evidence that either the label or model is wrong.

## Notebooks and visual reports

The maintained notebooks locate the repository root and add it to their import
path, so they work when an IDE starts the kernel in either the repository root
or `notebooks/`. Starting Jupyter from the repository root is still the clearest
default:

```bash
.venv/bin/jupyter lab
```

The main notebooks are:

- `notebooks/molecule_explanation.ipynb`: qualitative molecule-level CAM analysis;
- `notebooks/dataset_results.ipynb`: persisted classification and explanation
  summary;
- `notebooks/classification_diagnostics.ipynb`: errors, calibration, threshold
  sensitivity, and functional-group co-occurrence;
- `notebooks/explanation_diagnostics.ipynb`: classification/CAM agreement,
  SMARTS audit candidates, CAM concentration, and conservation;
- `notebooks/run_comparison.ipynb`: probability, decision, and CAM stability
  across aligned runs.

The reusable `ames.analysis` package builds molecule HTML dashboards, Markdown
diagnostic reports, PNG/SVG molecule exports, and plain dataset tables through
`tabulate`; the notebooks only configure and call those helpers. Molecule
exports use a consistent 8:9 canvas so two fit side by side on a 16:9 slide.
Prefer SVG for presentation software when PNG text appears blurry.

Dataset evaluation uses batches of 512, selects CUDA automatically when
available, and caches checkpoint- and dataset-specific results under
`logs/analysis-cache/`. `ames-analyze` owns this computation and cache; notebooks
read its completed run artifacts. Reports include the device, runtime, and cache
status.

For a reproducible non-notebook run, provide an explicit checkpoint:

```bash
.venv/bin/ames-analyze ckpt_path=/absolute/path/to/model.ckpt partition=test
```

The command prints both rounded tables and writes `classification.txt`,
`explanation.txt`, `per_class.csv`, `<partition>_predictions.csv`,
`predictions.parquet`, `cam_values.npz`, `explanation_metrics.csv`, `errors.csv`,
`overview.json`, and `provenance.json`. A checkpoint under
`logs/train/runs/<datetime>/checkpoints/` maps to
`logs/analyze/runs/<datetime>/`; multirun trials use `<datetime>-<trial>` to
remain distinct. Other checkpoint layouts fall back to the checkpoint stem.
The provenance file records checkpoint and processed-dataset hashes, evaluation
policy, model hyperparameters, and software versions. Override `use_cache=false`
to force recomputation.

`cam_values.npz` is safe to load with `numpy.load(..., allow_pickle=False)`. Its
`values` array has shape `[total_atoms, classes]`; `offsets[i]:offsets[i + 1]`
selects molecule `i`. The archive also stores `smiles`, `class_names`, the
separate output `bias`, and whether that bias was distributed into atom scores.
The packed `masks` array has the same shape as `values` and stores the
SMARTS-derived atom references needed for offline molecule reports.
`predictions.parquet` contains the dataset index and SMILES plus target, logit,
sigmoid probability, and thresholded prediction columns for every class.
`explanation_metrics.csv` has one row per molecule/class pair; plausibility
metrics are blank unless the target is positive and its SMARTS mask is non-empty.
`errors.csv` is the filtered false-positive/false-negative view, including the
probability and distance from the fixed 0.5 threshold.

Both maintained notebooks call `load_analysis_run()`. With no argument it loads
the latest complete directory under `logs/analyze/runs/`; pass a training
datetime such as `2026-07-14_20-05-26` to pin a run. The notebooks do not load a
checkpoint, rebuild a dataset, or rerun inference.

In headless environments, Matplotlib may warn that its default cache directory
is unwritable. Point it to a temporary writable directory before starting
Python or Jupyter:

```bash
export MPLCONFIGDIR=/tmp/matplotlib
```

## Development checks

Run these from the repository root:

```bash
.venv/bin/python -m compileall -q src
.venv/bin/ruff check src tests
.venv/bin/pytest
.venv/bin/ames-train --cfg job print_config=false
```

Tests use small synthetic molecules and temporary datasets where possible; they
do not modify the versioned train/validation/test CSV files.
