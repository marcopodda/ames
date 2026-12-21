# ames code review

Date: 2026-12-02. Scope: `src/`, `config/`, `tests/`, `logs/`, `data/`, and
`paper/outline.md`. Review is read-only. No code was changed.

Reference run: `logs/train/runs/2026-07-14_20-05-26` (checkpoint
`epoch_028.ckpt`, `self_contribution=true`) and its v4 analysis runs
`logs/analyze/runs/2026-07-14_20-05-26-{test,validation}`.

Short version: the code is clean, well tested and well documented for a
research project. The CAM maths, the plausibility metrics and the v4 data are
correct for the reported run. I found one bug that gives wrong numbers
silently (`ames-eval`), one data issue the paper must state (stereoisomer
overlap between splits), and a few smaller issues. Most of the extension work
is one new interface (attribution methods) and one new script (aggregate many
runs).

What I checked by running code (scripts in the appendix):

- v1, v2, v3 and v4 processed caches have identical `x`, `edge_index`,
  `edge_attr` and `y` for all splits. Only `mask` differs. So the July
  checkpoint (trained before v4) and the v4 analysis use the same inputs.
- Extended SMARTS reproduce all labels in all splits (0 mismatches).
- CAM conservation on test: max |sum of atom scores + bias - logit| = 4.6e-5.
- Test macro F1 recomputed from the checkpoint: 0.9854. This matches
  `TEST/classification.txt` and the `test/f1` row in `TRAIN/csv/metrics.csv`
  (that row comes from the best checkpoint, `epoch_028`). This closes the
  [CHECK] in section 3.1 of the outline.

---

## 1. Correctness: can make the paper's numbers wrong

### 1.1 `ames-eval` silently evaluates the wrong architecture (high)

`eval.py` builds the model from `config/model/default.yaml`, then loads the
checkpoint weights into it. The default is `self_contribution: false`. The
July model uses `self_contribution: true`. The residual has no parameters, so
the state dict loads with no error.

Measured on test with the July checkpoint:

| Architecture used at load | Macro F1 |
|---|---|
| `self_contribution=true` (correct) | 0.985 |
| `self_contribution=false` (what `ames-eval` does by default) | 0.489 |

`ames-analyze` is not affected: it uses `Model.load_from_checkpoint`, which
reads the saved hyperparameters. `train.py ckpt_path=...` (resume) has the
same problem as `eval.py`.

Fix:

- In `eval.py`, do `model = Model.load_from_checkpoint(cfg.ckpt_path)` and
  call `trainer.test(model, datamodule)` without `ckpt_path`. Remove `model`
  from `eval.yaml` defaults.
- In `train.py`, when `ckpt_path` is set, compare `cfg.model` with the
  checkpoint's `hyper_parameters` and fail on a difference.
- Add a test: save a checkpoint with `self_contribution=true`, run
  `evaluate()` with default config, assert the logits match.

### 1.2 Stereoisomers of training molecules are in validation and test (medium)

The docs say there is no exact or canonical SMILES overlap. That is true. But
164 of 1,452 test molecules (11.3%) and 64 of 725 validation molecules are
stereoisomers of a training molecule (same SMILES after removing stereo).
All 164 test pairs have identical labels. Within train, 251 molecules share
an InChIKey skeleton with another train molecule.

Measured effect on the July run (test):

| Subset | n | Macro F1 | Errors |
|---|---|---|---|
| all | 1,452 | 0.985 | 52 |
| overlap with train | 164 | 0.990 | 3 |
| no overlap | 1,288 | 0.985 | 49 |

The classification effect is small. CAM plausibility per class moves more on
small classes (amide top-k F1: 0.918 no-overlap vs 0.727 overlap, n small).
The headline numbers do not change much, but a reviewer can find this in five
minutes.

Fix (pick one, state it in Methods 2.1):

- Report main tables on the 1,288 no-overlap test molecules, or
- Re-split by stereo-free SMILES (group stereoisomers into one split) before
  the seed runs. This needs retraining, so do it together with the seed and
  ablation runs, not separately.

Add the dedup key (`MolToSmiles(mol, isomericSmiles=False)`) as a check in
`MolDataset.process` or in a test over the raw CSVs, so the claim in the docs
is enforced.

### 1.3 Core-mask gate accepts cores from a neighbouring group (low)

`masks.compute_masks` accepts a core match when it shares any atom with a
detection match. For ketone, the core `[CX3]=O` also matches an ester or acid
carbonyl. In an alpha-keto ester (`CCOC(=O)C(C)=O`) the ester carbonyl carbon
is a neighbour inside the ketone detection match, so the ester C=O enters the
ketone mask.

Count: 8 train and 1 validation molecule, 0 in test. Test numbers in the
paper are not affected.

Fix: gate on the central atom, not on any overlap. Add a small map from class
to (core atom index, detection atom index) that must be the same atom, for
example ketone `(0, 1)`, amide `(0, 1)`, nitro `(0, 1)`. Then bump
`CACHE_VERSION` to 5. Or keep v4 and state the 9 cases in the SI. Do the fix
before any retraining so the next runs use clean masks.

### 1.4 Optuna optimises the last epoch, not the best epoch (low now)

`train.py` returns `trainer.callback_metrics["val/f1"]` after `fit`. That is
the value at the last epoch. Checkpointing uses the best epoch. In the July
run: last 0.9867, best 0.9885. With early stopping (patience 8) the gap can be
larger.

The paper does not use Optuna (outline 2.3), so this does not affect
reported numbers. It matters if you tune for the ablations.

Fix: return `trainer.checkpoint_callback.best_model_score.item()` when
`optimized_metric` is the checkpoint monitor.

### 1.5 Training stops at the epoch limit, not at early stopping (medium for seeds)

`max_epochs: 30`. Best epoch is 28 of 0 to 29. `val/loss` still goes down at
epoch 29. Early stopping never triggered. So the model is under-trained and
the result depends on the epoch budget. With several seeds, some seeds will
be further from convergence than others, which inflates the seed SD.

Fix: set `max_epochs: 100` (or 150) and let early stopping decide. Training
takes about 30 s, so cost is not a concern.

### 1.6 Stale analysis directory loads by the documented name (medium)

`logs/analyze/runs/2026-07-14_20-05-26/` (no partition suffix) is a v3
analysis of validation (`cache_version: 3`), and it also has a
`test_predictions.csv` from another run. The README says "pass a training
datetime such as `2026-07-14_20-05-26` to pin a run". That call loads this
stale v3 directory.

Fix:

- Move that directory to `logs/analyze.old/`.
- In `load_analysis_run`, fail when `provenance["dataset"]["cache_version"]
  != MolDataset.CACHE_VERSION`.
- Delete `data/ames/processed/{train,validation,test}.pt` and the `-v2`,
  `-v3` files. They have the same graphs but old masks.

### 1.7 Summary rows mix two kinds of average (low, already noted)

In `explanation.txt` the top ROC-AUC and F1 are means over pairs (weighted by
class size). In `classification.txt` the top rows are class macros. The
outline already corrects this. Fix in code so it does not come back: write
both `pair_mean` and `class_macro` to `overview.json` and label them in the
text report.

### 1.8 Top-k precision, recall and F1 are the same number

With k = reference size, precision = recall = F1 for every pair, and Jaccard
= F1 / (2 - F1). Four columns hold one number. Report one hard metric (call
it "top-k recall" or "top-k overlap") plus ROC-AUC and AP. This also makes
room for a "mass in core" metric (share of positive attribution inside the
reference), which does not depend on k.

Ties in top-k are broken by atom index. CAM ties are rare except for
symmetric atoms, which are usually both in or both out of the mask. Low risk,
but say "ties broken by atom index" in Methods.

---

## 2. Reproducibility

### 2.1 The default config does not describe the reported model

`config/model/default.yaml` has `self_contribution: false`, and
`docs/decisions.md` says existing results use `false`. The only valid run
(July) uses `true`. Anyone who runs `ames-train` with defaults gets a
different model from the paper.

Fix: create `config/experiment/paper.yaml` with the exact paper settings
(`self_contribution: true`, `trainer: gpu`, `max_epochs`, seed). Or set
the default to `true` and update the test in `test_config_contracts.py` and
the docs. The first option is better because the ablation then has a clear
name.

### 2.2 Provenance lacks the code version and the raw data hash

`provenance.json` records the checkpoint and processed-data SHA256, but not
the git commit, whether the tree was dirty, or the raw CSV hashes. Training
runs record no provenance at all except `.hydra/`.

Fix (about 15 lines): a helper `run_identity()` that returns
`git rev-parse HEAD`, `git status --porcelain` is empty or not, and SHA256 of
the three raw CSVs. Call it in train, eval and analyze, and write
`provenance.json` in every run directory.

### 2.3 Cache invalidation is manual

`CACHE_VERSION` must be bumped by hand after changes to features, masks or
SMARTS. It was done correctly so far, but this is the most likely way to get
silently stale masks.

Fix: build the processed filename from a short hash of
`settings.SMARTS`, `settings.CORE_SMARTS`, `features.CATEGORICAL_VALUES` and
the source text of `features.py` and `masks.py`, for example
`test-4a1f9c.pt`. Keep `CACHE_VERSION` in the hash so you can still force a
rebuild.

### 2.4 Non-determinism

`deterministic: false` with 16-bit mixed precision on GPU and scatter-add in
message passing. The same seed does not give bitwise the same model. This is
fine for a seed study, but say so in Methods and do not claim exact
reproduction of the single-seed numbers.

### 2.5 The analysis cache is not worth its cost

`analysis/dataset.py` has about 100 lines of cache logic (key, JSON, npz,
two parquet files, atomic writes). A cold analysis of test takes 1.1 s. The
cache has one slot per partition, so with many checkpoints or methods each
run overwrites the previous one. Its key uses file path, size and mtime, not
content.

Fix: delete the cache and `use_cache` / `cache_path`. Less code, fewer
failure modes. If a future method (for example GNNExplainer) is slow, cache
its scores in its own run directory instead.

---

## 3. Design

These are small. The structure (datamodule, modules, explain, analysis, thin
Hydra entry points, thin notebooks) is good and fits the project size.

- `evaluate_dataset` (200 lines) does inference, CAM, classification
  metrics, plausibility metrics and table building in one loop. To add other
  attribution methods, split it into: (1) `predict(model, dataset)` returns
  logits per molecule; (2) `attribute(method, model, dataset)` returns packed
  `[total_atoms, classes]` scores and offsets; (3) `score(scores, masks,
  targets)` returns the per-pair table. Step 3 is method-independent and is
  the part to test hard. See 4.1.
- `predict_step` in `Model` and `predict_dataloader` in `DataModule` are
  unused by the analysis path. Remove them, or keep one path.
- `features.from_smiles` and `masks.QUERIES` (backward-compatible alias) are
  used only by tests. Low priority; leave or inline into the tests.
- `analysis/runtime.load_best_checkpoint` selects across runs by validation
  score. This is a notebook convenience that can choose a model with a
  different architecture. With seeds and ablations this becomes a trap. Remove
  it, or restrict it to one run directory.
- Two classification metric code paths: torchmetrics in Lightning and
  scikit-learn in analysis. They agree now (0.9854 both). Keep one source for
  the paper tables: the analysis output.
- `MixConv` docstring and `docs/architecture.md` should state that without
  `self_contribution` an atom's own features never enter its first-layer
  embedding. This is the key point for the halide discussion and the
  ablation.

---

## 4. Extensions

### 4.1 Other attribution methods

Add one function type and a registry. Nothing more is needed.

```python
# src/ames/explain/methods.py
# Each method returns float scores, shape [num_nodes, num_classes], for a batch.
AttributionFn = Callable[[Model, Batch], Tensor]

METHODS: dict[str, AttributionFn] = {
    "cam": cam_scores,                  # existing maths, batched
    "grad_x_input": grad_x_input,       # sum over node features
    "integrated_gradients": integrated_gradients,  # zero baseline, n_steps=50
    "saliency": saliency,
    "gnnexplainer": gnnexplainer,       # optional, slow, per graph
    "random": random_scores,            # seeded, lower baseline
    "atom_type": atom_type_prior,       # see below
}
```

- Gradient methods: loop over the 10 classes, take the gradient of the class
  logit with respect to `batch.x`, sum over the feature dimension. Captum
  works with PyG through `torch_geometric.explain` (`CaptumExplainer`), but a
  direct `torch.autograd.grad` loop is shorter and easier to check.
- `atom_type` baseline: score each atom by how often its element (or element
  plus hybridisation) is inside the class mask in the training set. This
  baseline matters for the paper: for halide it should be near perfect,
  because the core is the halogen atom. CAM top-k 0.39 below a trivial
  baseline is a stronger and clearer statement than 0.39 alone.
- Sign convention: CAM and gradients are signed, GNNExplainer is
  non-negative. Rank on the signed score for all methods and state it.
- `ames-analyze` gets `method=cam` in config; the run directory becomes
  `<train-run>-<partition>-<method>`; `explanation_metrics.csv` gets a
  `method` column. The scorer from section 3 stays the same for all methods.
- Test: for every method, output shape, finite values, and for CAM the
  conservation identity. For gradient x input on a linear toy model, the
  result equals the exact contribution.

### 4.2 Fidelity

`explain/metrics.py` already has fidelity and faithfulness functions. Add
`explain/perturb.py` with one explicit policy (zero the node features of the
selected atoms, keep the graph), and a deletion curve: remove top-k atoms by
score for k = 1..5, record the class probability drop. Run it for every
method from 4.1. This gives section 3.6 with little code.

### 4.3 Seeds and ablations

Hydra multirun already covers the grid:

```bash
ames-train -m +experiment=paper seed=1,2,3,4,5 \
  model.mp_params.self_contribution=true,false \
  model.mp_params.num_layers=0,1,2,3
```

Needed before this works well:

1. Fix 1.1, 1.4, 1.5, and (if you re-split) 1.2 and 1.3 first.
2. `num_layers=0` (MixConv only) gives a 1-hop model. This is the cleanest
   test of the halide spillover hypothesis. Check that `MPNetwork` accepts
   0 (the `ModuleList` is empty, so it should).
3. A small script `scripts/analyze_multirun.py` that takes a multirun
   directory, finds each trial's best checkpoint (the `epoch_*.ckpt`, not
   `last.ckpt`), and calls `analyze()` for each partition and method. Write
   an explicit `checkpoints.txt` list into the multirun directory so the
   selection is recorded.
4. A script `scripts/aggregate.py` that reads every analysis run's
   `per_class.csv` (or `explanation_metrics.csv`) and `provenance.json`
   (seed, `self_contribution`, `num_layers`, method) into one tidy table:
   `run, seed, self_contribution, num_layers, method, partition, class,
   metric, value`. Paper tables are then a `groupby().agg(["mean", "std"])`.
   The seed must be in provenance for this; today it is only in
   `.hydra/config.yaml` and `csv/hparams.yaml`. Add it (see 2.2).

### 4.4 Statistics

- Bootstrap 95% CI over molecules for per-class plausibility (outline 2.5).
  About 20 lines over `explanation_metrics.csv`. Resample molecules, not
  pairs, because pairs in one molecule are correlated.
- For method comparison on the same pairs, use a paired test (Wilcoxon
  signed-rank per class) or paired bootstrap of the difference. Do not
  compare overlapping CIs.
- Across seeds, report mean and SD over seeds, and keep the bootstrap CI for
  the single-model view.

### 4.5 Not recommended now

Scaffold split, new architectures, W&B, a database for results, or a
plugin system for methods. They add work and do not support the current
claim.

---

## 5. Suggested order

1. Fix 1.1 (eval) and 1.6 (stale run dir). Small, removes traps.
2. Decide on 1.2 (report on no-overlap subset, or re-split). Fix 1.3 and
   bump the cache version if you re-split.
3. 2.1 (paper experiment config), 2.2 (provenance with git and seed), 1.5
   (epochs), 1.4 (Optuna).
4. 4.1 method registry with `random` and `atom_type` first, then gradient
   methods. Remove the cache (2.5) while you split `evaluate_dataset`.
5. 4.3 seeds and ablations, then 4.4 statistics, then 4.2 fidelity.

---

## Appendix: checks run

All on the July checkpoint and the processed and raw data in `data/ames/`.

- Processed caches v1 to v4: tensors `x`, `edge_index`, `edge_attr`, `y`
  equal in all splits; `mask` differs only in v4.
- Duplicates: canonical SMILES overlap 0 across splits. Stereo-free SMILES
  overlap: train/test 164, train/validation 64, validation/test 22.
  No multi-fragment molecules.
- Label reproduction with extended SMARTS after `AddHs`: 0 mismatches.
- Core gate: core matches that overlap but are not contained in a detection
  match, excluding nitro (its detection SMARTS puts the oxygens inside a
  recursive term): ketone 7 train + 1 validation, amide 1 train. Examples:
  `CCOC(=O)C(C)=O`, `O=C(O)C(=O)C(=O)O`, `O=C1Nc2ccc([N+](=O)[O-])cc2C1=O`.
- Eval architecture mismatch: macro F1 0.985 vs 0.489 (section 1.1).
- CAM conservation on test: max absolute error 4.6e-5.
