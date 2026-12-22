# Decisions and open work

This file records deliberate choices that might otherwise look accidental.

## Active decisions

### Preserve the existing split

The task is in-distribution functional-group prediction. Exact and canonical
SMILES do not overlap across splits, and label prevalence is stable. Stereoisomers
do overlap: 164 test and 64 validation molecules have a training molecule with
the same stereo-free SMILES and identical labels. `ames-analyze` flags them
(`train_stereo_overlap`) and reports every split also without them. Re-split by
stereo-free SMILES if a reviewer or a larger effect requires it; that needs
retraining. A scaffold
split answers a different generalization question and is not required for the
current claim. Revisit only if the project begins claiming transfer to novel
chemical cores.

### Keep the 0.5 threshold as the baseline

The inclusive fixed threshold is simple, reproducible, and consistently used
by training metrics, evaluation, dashboards, and prediction export. Add
validation-selected thresholds only as a clearly labelled secondary analysis.

### Name the paper model in an experiment config

The paper model is the encoder network with the all-layer readout and
`self_contribution=true`, chosen in December 2026 over the local-branch readout
by a five-seed paired comparison (better hit@1 and top-k, slightly lower mass
in core). `config/experiment/paper.yaml` records it and the plain default
matches it; `readout=last` and `readout=local` are its ablation ladder, and
`self_contribution` is not ablated. Because `self_contribution` adds no
parameters, two architectures can share state-dict keys. Evaluation and
analysis therefore always build the model from checkpoint hyperparameters, and
resuming training checks the configured architecture against the checkpoint.

### Let early stopping set the training length

`max_epochs` is 100, so early stopping on `val/f1` (patience 8) decides, which keeps seed variation
about the model rather than about truncation.

### Preserve sum pooling

Sum pooling supports additive functional-group evidence and exact CAM logit
conservation. Do not replace it casually with mean/max pooling; doing so changes
both the classifier and explanation mathematics.

### Separate model selection from learning-rate scheduling

Checkpointing, early stopping, and Optuna maximize current `val/f1`. Macro
averaging matches the goal of treating all ten groups equally. The plateau
scheduler instead minimizes epoch-level `val/loss`, avoiding discontinuities
when logits cross the fixed classification threshold.

### Keep notebooks thin

Reusable evaluation, visualization, export, reporting, checkpoint-selection,
and batching helpers belong in `ames.analysis`. Notebooks contain experiment
configuration and calls into that package, not importable application logic.
Dataset results use plain `tabulate` output; browser-dependent molecule export
is isolated in `ames.analysis.visualization` and imported without side effects.

### Support CSV and TensorBoard only

CSV is the lightweight default; TensorBoard is installed and selectable.
W&B-specific configuration and cleanup were intentionally removed.

### Require explicit checkpoints for reproducible analysis

`ames-analyze` never scans training runs for a preferred checkpoint. The caller
must provide `ckpt_path`; the command hashes that checkpoint and the processed
dataset in `provenance.json`. There is no automatic best-checkpoint discovery:
with seeds and ablations it can pick a model with a different architecture. Analysis owns the selected partition's prediction and CAM exports;
`ames-eval` remains a test-metric command. The analysis run name is derived from
the checkpoint's training run datetime, with a trial suffix for multiruns, so
training and analysis artifacts can be matched directly.

### Separate functional-group detection from atom references

The provider's extended SMARTS generated molecule labels with RDKit after
`Chem.AddHs`; they are detection rules, not atom-boundary definitions. Version
4 keeps those rules unchanged and uses the provider's core SMARTS for
heavy-atom explanation masks. Core matches are gated by an overlapping valid
extended match, and temporary hydrogens never enter the graph mask. This
reproduces every supplied label and gives 100% positive-label mask coverage.

## Known sharp edges

- PyG cache invalidation follows a fingerprint of SMARTS, vocabularies, and
  preprocessing source. Inputs outside it (such as the RDKit version) still need
  a manual `CACHE_VERSION` bump.
- The core-mask gate accepts a core match that shares any atom with a detection
  match. In 8 training and 1 validation molecule (alpha-keto esters and acids)
  an ester or acid carbonyl enters the ketone mask. Test is not affected. Fix
  before the next retraining by gating on the central atom.
- Training runs are not bitwise reproducible (`deterministic: false`, GPU
  mixed precision, scatter-add). Report seed variation, not exact repeats.
- Feature vocabularies intentionally fail on unsupported chemistry.
- A non-empty reference is guaranteed for every positive label by the version-4
  preprocessing contract; lower coverage signals stale or invalid artifacts.
- CAM bias is separated from atom evidence by default because it is a
  class-level baseline, not chemical evidence. Legacy uniform allocation is
  available with `distribute_bias=True`.
- Notebook exports depend on local browser/PDF/SVG tooling.

## Updating this documentation

Update a guide in the same patch when changing one of its contracts. Remove
obsolete decisions rather than appending contradictory history. Quantitative
facts must state when they need recomputation.
