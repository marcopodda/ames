# Decisions and open work

This file records deliberate choices that might otherwise look accidental.

## Active decisions

### Preserve the existing split

The task is in-distribution functional-group prediction. Exact and canonical
SMILES do not overlap across splits, and label prevalence is stable. A scaffold
split answers a different generalization question and is not required for the
current claim. Revisit only if the project begins claiming transfer to novel
chemical cores.

### Keep the 0.5 threshold as the baseline

The inclusive fixed threshold is simple, reproducible, and consistently used
by training metrics, evaluation, dashboards, and prediction export. Add
validation-selected thresholds only as a clearly labelled secondary analysis.

### Keep self contribution disabled by default

Existing checkpoints and published/presentation results use the legacy
neighbour-only `MixConv` initialization. `self_contribution=true` is available
for a controlled retraining experiment after SMARTS corrections. The residual
adds no parameters, so old state dictionaries remain compatible.

### Preserve sum pooling

Sum pooling supports additive functional-group evidence and exact CAM logit
conservation. Do not replace it casually with mean/max pooling; doing so changes
both the classifier and explanation mathematics.

### Separate model selection from learning-rate scheduling

Checkpointing, early stopping, and Optuna maximize current `val/f1`. Macro
averaging matches the goal of treating all ten groups equally. The plateau
scheduler instead minimizes epoch-level `val/loss`, avoiding discontinuities
when logits cross the fixed classification threshold.

### Keep presentation code out of `src`

Dashboards, browser-based export, reports, and exploratory checkpoint selection
belong in `notebooks/`. Production explanation code contains attribution math
and scorers, not HTML/CSS or local browser assumptions.

### Support CSV and TensorBoard only

CSV is the lightweight default; TensorBoard is installed and selectable.
W&B-specific configuration and cleanup were intentionally removed.

## Pending external input

Chemists are auditing the SMARTS definitions, especially amine, carboxylic
amide, and nitro semantics. Do not patch these patterns speculatively.

When corrected patterns arrive:

1. record their provenance and intended atom boundary;
2. update the ordered mapping without changing class order;
3. bump `MolDataset.CACHE_VERSION`;
4. rebuild all splits;
5. recompute label-mask coverage;
6. regenerate molecule and dataset dashboards/reports;
7. compare legacy CAM first, then optionally retrain with self contribution.

## Known sharp edges

- `notebooks.runtime.load_best_checkpoint()` compares recorded validation
  scores. Scores from runs using different metric definitions are not directly
  comparable; use an explicit checkpoint in that case.
- PyG cache invalidation is manual.
- Feature vocabularies intentionally fail on unsupported chemistry.
- SMARTS plausibility is conditional on a non-empty reference mask; coverage
  must accompany it.
- CAM bias is separated from atom evidence by default because it is a
  class-level baseline, not chemical evidence. Legacy uniform allocation is
  available with `distribute_bias=True`.
- Notebook exports depend on local browser/PDF/SVG tooling.

## Updating this documentation

Update a guide in the same patch when changing one of its contracts. Remove
obsolete decisions rather than appending contradictory history. Quantitative
facts must state when they need recomputation.
