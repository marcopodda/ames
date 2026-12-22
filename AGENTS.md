# Repository Guide for Coding Agents

## Purpose and scope

This repository trains and explains a graph neural network that predicts ten
functional-group labels for molecules in the AMES dataset. The main stack is
Python 3.13, PyTorch, PyTorch Geometric (PyG), Lightning, Hydra, RDKit, and
TorchMetrics.

Treat this file as the durable map for work in this checkout. Re-read the
relevant source before changing behavior: the repository is small and active,
and parts of the explanation pipeline may be work in progress.

For non-trivial work, refresh the relevant focused guide under `docs/` using
`docs/README.md` as the router. Those guides preserve architecture, workflow,
methodology, and decision context that should not be reconstructed from memory.

## Working-tree safety

- The checkout may contain user-authored, uncommitted research work. Inspect
  `git status --short` and the relevant diff before editing. Never discard,
  overwrite, or broadly reformat unrelated changes.
- Generated data under `data/ames/processed/` and experiment output under
  `logs/` are ignored. Do not assume ignored files are reproducible or safe to
  delete without checking.
- Notebooks are research surfaces and produce noisy diffs. Prefer changing
  library code under `src/ames/`; edit a notebook only when the task concerns
  the experiment itself.
- Maintained notebook import cells locate `pyproject.toml` in the current path
  or its parents and prepend that project root to `sys.path`. Preserve this
  bootstrap so IDE kernels started inside `notebooks/` can import the local
  helper package.
- A small public-contract test suite lives under `tests/`. Keep validation
  explicit and proportionate to the change, and extend the suite alongside new
  behavior or bug fixes.

## Environment and reliable commands

The repository has a working in-repo virtual environment. Prefer its executables
so commands use the locked environment:

```bash
.venv/bin/python --version
.venv/bin/python -m compileall -q src
.venv/bin/pytest
.venv/bin/ruff check src
.venv/bin/ames-train --cfg job trainer=cpu print_config=false
```

Dependency installation/update is managed by `uv`:

```bash
uv sync
```

The project defaults paths in `ames.settings`, so a `.env` file is not required
when working from this checkout. Environment variables override the defaults:

- `PROJECT_ROOT`: repository root; defaults to this checkout.
- `DATA_DIR`: parent of the `ames/` dataset directory; defaults to `data/`.
- `CONFIG_DIR`: Hydra config directory; defaults to `config/`.
- `LOG_DIR`: run output root; defaults to `logs/`.

These environment-backed paths are normalized with `Path.resolve()` when
`ames.settings` is imported. With no overrides, `PROJECT_ROOT` is derived from
the installed/imported `src/ames/settings.py` location, not from the shell's
current directory. `DATA_DIR`, `CONFIG_DIR`, and `LOG_DIR` then default beneath
that project root. If an override is relative, however, it is resolved against
the process working directory at import time; prefer absolute overrides.

In a restricted or headless environment, set `MPLCONFIGDIR` to a writable
temporary directory before importing plotting code to avoid Matplotlib cache
warnings, for example `MPLCONFIGDIR=/tmp/matplotlib`.

The default training and evaluation configs use automatic accelerator selection.
Use `trainer=cpu` for cheap checks or `trainer=gpu` to require CUDA mixed
precision:

```bash
.venv/bin/ames-train trainer=cpu trainer.max_epochs=1 \
  print_config=false logger=null
.venv/bin/ames-eval trainer=cpu ckpt_path=/absolute/path/to/model.ckpt
.venv/bin/ames-train tuner=optuna trainer=cpu
```

Hydra overrides use its normal `key=value` syntax. Runs go beneath
`${LOG_DIR}/{train,eval}/{runs,multiruns}/...`. The distinction between the
project root, process working directory, and run output directory is critical;
see the dedicated path section below before adding file I/O.

## Repository map

```text
src/ames/
  settings.py             paths and ordered functional-group SMARTS definitions
  train.py                Hydra/Lightning training entry point
  eval.py                 checkpoint test entry point
  analyze.py              checkpoint-pinned dataset analysis + artifacts
  datamodule/
    dataset.py            CSV -> cached PyG InMemoryDataset
    features.py           RDKit molecule -> node/edge graph features
    masks.py              SMARTS-derived per-node explanation ground truth
    datamodule.py          Lightning split setup and PyG data loaders
  modules/
    conv.py               MixConv and GIN-based MPNetwork
    mlp.py                MLP used inside each GIN layer
    model.py              Lightning module, metrics, optimizer, predictions
  attribute.py            post-hoc attributions (ames-attribute) for one checkpoint
  paper_analysis.py       paper analyses on one checkpoint (ames-paper-analysis)
  explain/
    cam.py                node-level class activation contributions
    posthoc.py            IG, GradientSHAP, DeepLift, saliency, occlusion per atom
    metrics.py            explanation localization metrics
  analysis/
    dataset.py            batched dataset evaluation and tabulated reports
    visualization.py      molecule dashboards and PNG/SVG export
    report.py             deterministic per-molecule Markdown reports
    runtime.py            single-graph batching
  utils/
    task.py                runtime display, task finalization, Optuna metric extraction
    provenance.py          git state, data hashes, software versions, JSON output
    instantiate.py         strict Hydra callback/logger construction
    hyperparameters.py     resolved experiment and parameter logging
    config_display.py      Rich configuration tree
    ranked_logger.py       distributed-rank-aware logging
config/                    composable Hydra config groups
data/ames/raw/             versioned train/validation/test CSV files
data/ames/processed/       ignored PyG caches created by MolDataset
notebooks/
  molecule_explanation.ipynb
                          CAM exploration and qualitative evaluation
  dataset_results.ipynb   persisted dataset-wide result summary
  classification_diagnostics.ipynb
                          errors, calibration, thresholds, co-occurrence
  explanation_diagnostics.ipynb
                          CAM/SMARTS agreement, concentration, conservation
  run_comparison.ipynb    classification and CAM stability across runs
logs/                      ignored Hydra/Lightning outputs and checkpoints
tests/                     lightweight pytest public-contract checks
scripts/run_experiments.sh all paper experiments end to end (needs ../gxai-eval)
docs/                      durable architecture, workflow, and methodology guides
```

## Data contract and preprocessing

The versioned CSV schema is:

```text
smiles, halide, amine, carboxylic_esters, ketone, ether,
carboxylic_acid, arene, carboxylic_amides, nitro, hydroxyl
```

Current split sizes are 5,078 train, 725 validation, and 1,452 test molecules
(excluding headers). Labels are multilabel binary vectors of width 10.

`MolDataset(partition)` expects exactly `train`, `validation`, or `test`. The
datamodule passes Hydra's `${paths.data_dir}/ames` explicitly; direct dataset
construction defaults to `settings.DATA_DIR / "ames"`. PyG maps each raw CSV to
the cache `processed/<partition>-v<CACHE_VERSION>-<preprocessing key>.pt`. Each graph contains:

- `x`: float node features, shape `[num_atoms, 22]`.
- `edge_index`: directed edges in both directions, shape `[2, num_edges]`.
- `edge_attr`: float bond features, shape `[num_edges, 8]`.
- `y`: float multilabel target, shape `[1, 10]`.
- `smiles`: original SMILES string.
- `mask`: integer core-SMARTS membership per atom and class, shape
  `[num_atoms, 10]`.

Feature dimensions are not generic despite being exposed through dataset
properties. `features.py` hard-codes supported atom categories and reshapes to
22 features; unknown atomic numbers, chirality, hybridization, bond types, or
stereo values raise through `list.index`. Changing feature maps requires
rebuilding all processed datasets. Fixed node, edge, and output dimensions are
injected and validated by `Model`; they are not Hydra experiment options.

The processed filename carries `preprocessing_key()`, a short hash of the
SMARTS mappings, feature vocabularies, the source of `features.py` and
`masks.py`, `MolDataset.process`, and `CACHE_VERSION`. A change to any of them
builds a new cache automatically; old caches are not deleted. Bump
`CACHE_VERSION` only to force a rebuild for an unhashed input (for example a
new RDKit version). Verify graph shapes and masks after a rebuild. Analysis
provenance stores the key, and `load_analysis_run()` refuses runs whose key (or,
for older runs, cache version) differs from the current code unless
`allow_stale=True`.

Each CSV row is parsed into one RDKit molecule shared by graph featurization
and SMARTS masking. Targets must be complete binary values, and all SMARTS
patterns must compile at import time. `DataModule.setup(None)` initializes all
splits; repeated setup calls reuse loaded in-memory datasets. Feature and label
dimensions are schema constants and remain available before setup or in a
test-only lifecycle.

`settings.SMARTS_NAMES` is derived from dictionary insertion order. That order
is a cross-cutting class-index contract shared by CSV columns, `y`, masks,
network outputs, prediction CSV columns, legends, and explanation metrics.
Never reorder or rename entries in isolation.

## Model and training flow

The paper model's forward path is:

```text
SMILES -> RDKit graph -> a_i = W_a x_i, e_ij = W_e b_ij   (linear encoders, no neighbours)
       -> MixConv(a, e) -> repeated GINConv(MLP)
       -> per atom [a_i ; h_i^mix ; h_i^1 ; ... ; h_i^L] -> global_add_pool
       -> Linear(views * embedding, 10) -> graph logits
```

`MixConv` concatenates each source-node message with its edge embedding, sums
incoming messages, then applies a linear layer after ReLU;
`mp_params.self_contribution` adds the atom's own encoding as a parameter-free
residual. GIN layers do not use edge attributes. `mp_params.readout` picks the
per-atom views pooled into the head: `all` (the paper model), `local` (atom
encoding + last layer) or `last` (last layer only). `last` and `local` are the
ablation ladder: base, + atom encoding, + every layer. Every variant keeps CAM
an exact logit decomposition.

`config/model/default.yaml` and `config/experiment/paper.yaml` both select the
paper model (`readout: all`, `self_contribution: true`). `self_contribution`
adds no parameters, so two architectures can share state-dict keys.
Graph embeddings use sum pooling, which is essential to the CAM decomposition.

`Model` uses `BCEWithLogitsLoss`; prediction uses the fixed, inclusive 0.5
sigmoid threshold, implemented once as `classify_logits(logits) -> logits >=
0`. TorchMetrics computes macro multilabel accuracy, F1, precision, and recall
from thresholded predictions, plus macro AUROC and average precision from raw
logits. Current-epoch `val/f1` drives checkpointing, early stopping, and Optuna;
ReduceLROnPlateau monitors epoch-level `val/loss` in `min` mode. If metric
semantics or naming changes, update the relevant consumers together.

The default model assumes 22 node features, 8 edge features, two GIN layers, a
64-wide embedding, and 10 outputs. The default optimizer is Adam at `5e-3`.
Optuna searches learning rate and embedding width over 20 trials.

Lightning lifecycle details worth preserving:

- `DataModule.setup("fit")` creates train/validation; `setup("test")` creates
  test. There is no Lightning predict path; `ames-analyze` owns predictions.
- `ames-eval` and `ames-analyze` build the model from the checkpoint's saved
  hyperparameters (`Model.load_from_checkpoint`). Never load weights into a
  config-built model: `self_contribution` adds no parameters, so the wrong
  architecture loads without error. `ames-train ckpt_path=...` (resume) checks
  the configured architecture against the checkpoint and fails on a difference.
- When the checkpoint callback monitors the optimized metric, `ames-train`
  returns the best checkpoint's score to Optuna, not the last epoch's value.
- Analysis predictions are stored as rows, so duplicate SMILES remain distinct.
- `ames-analyze` owns persisted predictions and CAM values for its selected
  partition; `ames-eval` only evaluates the test split.
- Lightning owns the epoch reset lifecycle for logged TorchMetrics objects.

## Explanation flow and invariants

The explanation path relies on the model's sum pooling and final linear layer.
`cam()` temporarily switches the model to evaluation mode without leaving its
device or training state changed. It gets pre-pooling node embeddings and
computes per-node, per-class atom evidence as:

```text
importance = node_embedding @ output_weight.T
```

The output bias is returned separately, and `importance.sum(0) + bias`
reconstructs the graph logits. Bias separation is enabled by default because
the class baseline is not atom-specific evidence; pass `distribute_bias=True`
to reproduce the legacy uniform allocation. Preserve the reconstruction
identity when changing pooling, output heads, or attribution code. `cam()`
currently assumes a single graph batch (`batch.y[0]`, `batch.smiles[0]`). Use
`batch_graph(dataset, index)` from `ames.analysis.runtime` for notebook-style
calls.

Ground-truth explanation masks use a two-stage provider-defined SMARTS
contract. RDKit temporarily adds explicit hydrogens and applies the extended
patterns that generated the CSV labels; core SMARTS then select heavy-atom
reference members inside a valid extended match. Temporary hydrogen indices are
discarded so masks remain aligned with the implicit-hydrogen model graph.
Version-4 detection reproduces every supplied label and yields 100% positive
mask coverage for every class and split.

Explanation metrics are separated by what they validate:

- `plausibility_metrics()` compares soft importances with SMARTS ground truth,
  reporting ROC-AUC, average precision, top-k accuracy/F1/precision/recall/
  Jaccard, and sparsity. It supports one label or macro multilabel evaluation.
- `fidelity_metrics()` consumes probabilities already measured on original,
  explanation-only, and complementary graphs. It reports sufficiency,
  comprehensiveness, and their F1-style fidelity balance.
- `faithfulness_correlation()` and `infidelity()` compare attributions with
  caller-measured prediction drops under an explicit perturbation policy.
- `explanation_stability()` compares explanations for equivalent nearby inputs.

Keep graph perturbation outside the scorer: deleting nodes, masking features,
or replacing inputs create different distributions and are not interchangeable.
For plausibility, top-k selection is stable and always selects exactly `k`
nodes. ROC-AUC is `nan` for a ground-truth column containing only one class;
labels with no positive ground-truth atoms are not localization tasks, so every
plausibility metric is `nan` for them and macro aggregation excludes them. This
keeps ranking, accuracy, overlap, and sparsity metrics on the same active-label
denominator; otherwise absent labels artificially produce perfect accuracy but
zero F1/precision/recall/Jaccard. An all-positive mask still has undefined
ROC-AUC. Do not replace undefined metrics with artificial perfect or zero scores.

The explanation dashboard uses the same class order and a fixed ten-color
palette. Each atom's
outline is a segmented ring containing every positive class contribution;
colour identifies the class and opacity encodes magnitude after one global
normalization over the molecule's CAM matrix. Opacity ranges from 0.4 to 1.0 so
minority contributions remain visible. The target and predicted class captions
reuse the same canonical RGB colours. When a mask is supplied, the dashboard
places model evidence beside a separately titled RDKit SMARTS reference; the
reference uses fully opaque rings for binary atom membership and labels an
empty mask explicitly. `render_explanation(results, metrics, ground_truth)`
returns self-contained HTML with scoped responsive and print CSS; display it via
`IPython.display.HTML` or embed it in a standalone report. UI text prefers Inter,
then Cantarell, then DejaVu Sans through CSS fallback; SMILES use DejaVu Sans
Mono. The optional metrics dictionary fills a dedicated plausibility card; omit
it when no ground-truth mask is available. `export_explanation(results, metrics,
output_path)` selects the format from the output suffix. PNG uses local headless
Chrome at 3x density for an exact 2400x2700 8:9 image; SVG uses Chrome PDF plus
`pdftocairo` to preserve vector text and shapes. Both are sized so two
explanations fit side-by-side on a 16:9 slide.
The canonical layered layout places the molecule above a two-column row holding
the legend and metrics, independent of notebook or export viewport; keep export
paths explicit in notebooks. RDKit SVG is embedded directly, so
the dashboard has no Matplotlib, rasterization, or external `resvg` dependency.
Negative contributions are intentionally omitted because they oppose the
prediction and require a distinct visual channel.

Ground-truth and model-prediction chips belong inside their corresponding
comparison panels: predictions above model evidence and ground truth above the
RDKit SMARTS reference. Keep each chip group tied to its panel rather than
restoring a detached shared header.

`save_explanation_report(results, ground_truth, metrics, output_path,
image_path=...)` writes a deterministic Markdown companion for each exported
molecule. It records aggregate and per-class metrics, exact ground-truth/top-k
atoms, positive-label/empty-mask inconsistencies, and high-AUROC/low-F1
ranking-overlap discrepancies. Reports deliberately use rule-based evidence,
not generated scientific prose; treat boundary warnings as prompts to inspect
SMARTS annotations rather than automatic chemical conclusions. Adjacent
top-k/reference mismatches should distinguish message-passing spillover from a
narrow provider-defined core. A positive-label/empty-mask finding violates the
version-4 preprocessing contract and should trigger a stale-cache or
detection/core audit.

`run_model(model, dataset, batch_size=..., device=...)` is the efficient
dataset-wide pass used by `ames-analyze`; it returns the prediction table,
packed CAM data, one explanation row per molecule/class pair, and timing.
`summarize(predictions, explanation_metrics, molecules=None)` turns those rows
into the per-class table and overview, for all molecules or a boolean subset.
`evaluate_dataset()` chains both. There is no evaluation cache: a cold test
analysis takes about one second.
It defaults to batches of 512 and automatically uses CUDA when available. It
computes node embeddings once per PyG batch, converts each batch to NumPy once,
and only then splits atom-level CAM importances by molecule. Its per-class
explanation-plausibility averages include positive molecule-class pairs with
non-empty SMARTS masks; the accompanying coverage column is therefore required
context.
A coverage value below 100% violates the version-4 preprocessing contract and
indicates stale or invalid artifacts, not poor CAM explanation. In user-facing reports prefer "explanation
plausibility" and "coverage" over the field-specific term "localization".
Dataset tables label the positive ground-truth count as "Count" and the subset
with a non-empty mask as "Core reference". Classification and explanation remain
separate plain-text reports formatted with `tabulate`; there is no dataset-level
HTML or browser export layer. The reports state their averaging contracts:
classification summaries are macro across classes, classification table values
are per class, and explanation rows average molecule-level metrics within a
class. Explanation summaries are given both as class macros and as means over
molecule/class pairs. Top-k uses k equal to the reference size, so top-k
precision, recall, and F1 are equal; reports show one "Top-k" value.

`ames-analyze ckpt_path=/absolute/path/model.ckpt` is the reproducible analysis
entry point. It requires an explicit checkpoint, evaluates one configured split,
prints the classification and explanation tables, and writes
`classification.txt`, `explanation.txt`, `per_class.csv`,
`<partition>_predictions.csv`, `predictions.parquet`, `cam_values.npz`,
`explanation_metrics.csv`, `errors.csv`, `overview.json`, and
`provenance.json` beneath its Hydra output directory. For validation and test
it flags molecules that are stereoisomers of a training molecule
(`train_stereo_overlap`) and also writes `per_class_no_train_stereo_overlap.csv`
plus matching report sections. The Parquet table retains
targets, raw logits, sigmoid probabilities, and thresholded predictions. The
explanation table contains every molecule/class pair, with plausibility values
defined only for positive targets with non-empty SMARTS masks. The directory
name comes from the training run containing the checkpoint and appends the
analyzed partition; multirun names retain the trial number. The CAM archive packs all atom-by-class values into one
matrix and uses offsets to preserve variable molecule sizes without pickled
objects. Provenance includes hashes
of the checkpoint, processed dataset, and raw CSVs, the preprocessing key and
cache version, git commit and dirty flag, the training seed (read from the
training run's `provenance.json` or `.hydra/config.yaml`), class order,
threshold, device, model hyperparameters, and software versions. `ames-train`
and `ames-eval` also write `provenance.json` into their run directories. Report
artifacts belong only in `${paths.output_dir}`.

Post-hoc diagnostics live in `ames.analysis.diagnostics` and operate only on an
`AnalysisRun`. They cover calibration and threshold curves, error taxonomy,
label co-occurrence, classification/explanation agreement, SMARTS audit queues,
CAM concentration and conservation, and aligned cross-run stability. Maintained
notebooks are thin views over these functions. Test-split threshold optima and
calibration estimates are diagnostic only; any policy must be selected on a
validation analysis and then evaluated unchanged on test.

## Hydra configuration relationships

- `config/train.yaml`: top-level train composition; defaults to CSV logging,
  automatic accelerator selection, and seed 1234.
- `config/eval.yaml`: requires `ckpt_path`; evaluates the test split only; has
  no model group because the architecture comes from the checkpoint.
- `config/experiment/paper.yaml`: settings of the reported model (encoder,
  all-layer readout, `self_contribution: true`, GPU mixed precision). Use `+experiment=paper`.
- `config/attribute.yaml`: requires `ckpt_path`; post-hoc attributions for the
  positive labels of one split, written to `attributions.npz`.
- `config/paper_analysis.yaml`: requires `ckpt_path`; reads that checkpoint's
  analyze and attribute runs and writes the paper tables, figures and
  `report.md`.
- `config/analyze.yaml`: requires `ckpt_path`; produces dataset analysis reports
  predictions, packed CAM values, and provenance for one split.
- `config/model/default.yaml`: tunable architecture, Adam settings, and plateau
  scheduler; fixed input/output dimensions live in source contracts.
- `config/datamodule/default.yaml`: batch size and worker settings.
- `config/callbacks/default.yaml`: complete checkpoint, early-stopping, summary,
  and progress-bar definitions monitoring current-epoch `val/f1`.
- `config/trainer/default.yaml`: portable automatic accelerator selection;
  `cpu.yaml` and `gpu.yaml` provide explicit overrides, with mixed precision on
  GPU.
- `config/tuner/optuna.yaml`: switches Hydra to multirun and maximizes the same
  current validation metric.
- `config/paths/default.yaml` and `config/hydra/default.yaml`: environment-backed
  paths and timestamped output layout.

Prefer a Hydra override over hard-coding experiment settings in Python. When
adding a configurable component, add a `_target_` config and instantiate it in
the same pattern as existing datamodule/model/callback/logger objects.

### Project root, working directory, and output directory

Do not use these paths interchangeably:

| Concept | Value in a normal repo-root launch | Meaning and correct use |
|---|---|---|
| `settings.PROJECT_ROOT` / `paths.root_dir` | `/home/user/code/ames` | Stable source/project root. Use as the base for repository-owned resources. |
| `HydraConfig.get().runtime.cwd` / `paths.work_dir` | `/home/user/code/ames` | Original directory from which the command was launched. It is not intrinsically the project root. |
| `os.getcwd()` | `/home/user/code/ames` | Current process directory. In this project it remains the launch directory because Hydra does not chdir. |
| `HydraConfig.get().runtime.output_dir` / `paths.output_dir` | `/home/user/code/ames/logs/train/runs/<timestamp>` | Unique directory for artifacts belonging to this job. |
| `paths.log_dir` / `settings.LOG_DIR` | `/home/user/code/ames/logs` | Parent under which Hydra creates all train/eval run and sweep directories. |

Both entry points use `@hydra.main(version_base="1.3", ...)`. The composed Hydra
config explicitly sets `hydra.job.chdir: false`. Hydra creates
`runtime.output_dir` but does
**not** call `os.chdir(output_dir)`. Consequently:

- `hydra.runtime.cwd` records the original launch directory.
- `os.getcwd()` remains that launch directory during `train()`/`evaluate()`.
- A bare relative `Path("file")`, `open("file")`, or third-party relative path
  goes under the launch directory, **not** automatically under the project root
  or run output directory.
- Launching the installed `ames-train` command from another directory leaves
  `PROJECT_ROOT` anchored to this source checkout by `settings.py`, but makes
  `paths.work_dir` and bare relative paths point to that other directory.

This project's run directory is explicitly absolute in normal use because
`hydra.run.dir` and `hydra.sweep.dir` begin with `${paths.log_dir}`, and
`settings.LOG_DIR` exports an absolute environment value before config
composition. The layouts are:

```text
single run: ${LOG_DIR}/${task_name}/runs/YYYY-MM-DD_HH-MM-SS
multirun:   ${LOG_DIR}/${task_name}/multiruns/YYYY-MM-DD_HH-MM-SS/${hydra.job.num}
```

Each job directory contains Hydra metadata in `.hydra/` and the job log
(`train.log` or `eval.log`). Other configured artifact consumers are:

- Lightning `Trainer.default_root_dir` -> `paths.output_dir`.
- checkpoints -> `paths.output_dir/checkpoints/`.
- CSV logger -> `paths.output_dir/csv/`.
- TensorBoard logger -> `paths.output_dir/tensorboard/`.
- analysis prediction and CAM export -> `HydraConfig.runtime.output_dir`.

File-placement rules for all future changes:

1. Put run-specific, generated artifacts (checkpoints, predictions, metrics,
   plots, reports, temporary run products) under `cfg.paths.output_dir` or
   `HydraConfig.get().runtime.output_dir`.
2. Locate repository-owned resources relative to `settings.PROJECT_ROOT` or a
   dedicated absolute config field rooted at `paths.root_dir`.
3. Locate dataset inputs through `settings.DATA_DIR`/`paths.data_dir`, and Hydra
   configs through `settings.CONFIG_DIR`. Do not derive either from the current
   working directory.
4. Use `paths.work_dir` only when launch-directory semantics are truly intended,
   such as resolving a user-supplied relative CLI path. Make that policy
   explicit; for a checkpoint override, prefer an absolute path.
5. Never write generated artifacts with an unqualified relative path. It will
   currently pollute the launch directory and would silently change behavior if
   `hydra.job.chdir=True` were introduced later.
6. Do not change `hydra.job.chdir` casually. Enabling it would redirect every
   unresolved relative path to the per-job output directory and could break
   code that accidentally depends on the current launch-directory behavior.

Two implementation details deserve special attention. `MolDataset` currently
reads `settings.DATA_DIR` directly rather than `cfg.paths.data_dir`, and
`load_analysis_run()` reads `settings.LOG_DIR`; config overrides to
`paths.data_dir` or `paths.log_dir` alone therefore do not redirect these direct
library calls. Prefer keeping environment variables and their corresponding
config values aligned until these dependencies are unified.

Official Hydra references for this contract are the
[output/working-directory documentation](https://hydra.cc/docs/1.2/tutorials/basic/running_your_app/working_directory/),
the [Hydra runtime configuration overview](https://hydra.cc/docs/1.3/configure_hydra/intro/),
and the [1.2 working-directory behavior change](https://hydra.cc/docs/1.3/upgrades/1.1_to_1.2/changes_to_job_working_dir/).

## Validation strategy

Start with the cheapest relevant checks and expand when behavior changes:

1. Inspect `git diff --check` and the focused diff.
2. Run `.venv/bin/python -m compileall -q src`.
3. Run `.venv/bin/pytest` for the public-contract suite, or a focused test file
   while iterating.
4. Run `.venv/bin/ruff check src tests`.
5. Compose the affected Hydra job with `ames-train --cfg job ...` or
   `ames-eval --cfg job ...`.
6. For data changes, load all splits and assert keys, dimensions, label order,
   and representative masks after deliberately rebuilding caches.
7. For model changes, run a CPU forward/training batch and check logits are
   `[batch_size, 10]`, loss is finite, and gradients reach the intended layers.
8. For explanation changes, assert CAM logit reconstruction, plus
   empty/full-mask, tied-importance, perturbation, and undefined-metric cases.
9. Run a one-epoch CPU smoke train only when the change crosses the full
   training path; full 30-epoch or Optuna runs are expensive and not default
   validation.

Avoid using the versioned train/validation/test splits as disposable fixtures.
When adding tests, prefer tiny synthetic RDKit molecules/PyG graphs and temporary
directories. A focused `tests/` suite for features, masks, model shapes,
attribution conservation, metric edge cases, and prediction export is the
highest-value missing workflow improvement.

## Known sharp edges and maintenance priorities

- The contract suite covers dataset caching and batching, Lightning lifecycle,
  CAM conservation/state restoration, explanation metric edge cases, strict
  Hydra utilities, and prediction export. Extend these focused tests whenever a
  public invariant changes.
- Keep README commands, metric semantics, cache guidance, and Hydra path
  behavior synchronized with their tested source/config contracts.
- Processed caches are keyed by a preprocessing fingerprint; analysis runs from
  older preprocessing are refused by `load_analysis_run()`.
- There is no automatic best-checkpoint selection. Notebooks load completed
  analysis artifacts through `load_analysis_run()` and perform no inference.
- Core dimensions and label order are source-owned contracts shared with
  metrics and plotting. `Model` validates them; change the remaining consumers
  together.

When asked to improve reliability, prioritize small regression tests and
explicit invariants before refactoring. When a metric or explanation looks
surprising, verify the target quantity, threshold/tie behavior, class averaging,
and cached mask provenance before adjusting the implementation.
