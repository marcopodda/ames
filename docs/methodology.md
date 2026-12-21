# Methodology and interpretation

## Scope of the task

The model detects functional groups for molecules drawn from the AMES data
distribution. The existing split has no exact or canonical-SMILES overlap and
similar class prevalences across train, validation, and test. It does have
stereoisomer overlap (164 of 1,452 test molecules); report results also on the
no-overlap subset that `ames-analyze` writes. It is not a
scaffold-held-out benchmark, and the project does not currently claim
generalization to unfamiliar chemical cores.

Do not add methodological complexity merely for appearance. Add an experiment
when it resolves a concrete uncertainty in the classifier, explanation, or
chemical annotation.

## Classification metrics

This is multilabel classification with a fixed inclusive threshold of 0.5.

- Macro F1/precision/recall treat each functional group equally.
- Accuracy can remain high because most class-instance pairs are negative.
- AUROC and average precision use continuous logits and measure ranking.
- High AUROC with lower F1 is not contradictory: ranking can be good while the
  fixed threshold gives weak binary decisions.

Never tune thresholds on test data. If threshold calibration is investigated,
select it on validation data, freeze it, and retain fixed-0.5 results as the
reproducible baseline.

## Explanation quantities

CAM gives an exact additive decomposition of the model logit, but it is not by
itself a causal explanation. Message passing mixes local information before
the final node contributions are calculated.

Separate evaluation claims:

- **Plausibility:** agreement with the SMARTS-derived atom reference.
- **Fidelity:** sufficiency and comprehensiveness under an explicit graph
  perturbation.
- **Faithfulness:** correlation between attribution and measured prediction
  changes.
- **Stability:** agreement under equivalent or nearby inputs.

Current dataset reports primarily establish plausibility. Do not describe them
as proof that highlighted atoms causally determine the prediction.

Plausibility conventions:

- ROC-AUC and average precision use raw CAM values; do not min-max normalize.
- Hard metrics use a stable exact top-k mask, with `k` equal to reference-mask
  positives unless explicitly supplied.
- An absent reference class has no atom-localization task; its metrics are
  `NaN` and excluded from macro aggregation.
- An all-positive reference has undefined ROC-AUC.
- CAM separates the output bias from atom evidence by default. The optional
  legacy uniform allocation does not change within-class ranking, but can
  affect cross-class displayed magnitude.
- Positive-only rings show supporting evidence; an unhighlighted atom may still
  have a strong negative contribution.

The optimized plausibility kernel computes ROC-AUC and average precision from
one grouped stable sort and derives hard metrics from one top-k confusion
matrix. Tests compare it with scikit-learn across tied scores and edge cases;
preserve that equivalence when changing metric code.

## SMARTS ground truth

SMARTS masks are rule-based reference annotations, not experimentally observed
causal explanations. The provider's extended SMARTS detect valid groups after
RDKit adds explicit hydrogens; separate core SMARTS define the heavy atoms used
for explanation evaluation. This reproduces every supplied label in all three
splits with zero mismatches. Version-4 positive-label mask coverage is 100% for
every class and split.

The core definitions encode an annotation boundary rather than a unique
chemical truth. For example, the amine core is the nitrogen atom, while the
nitro core is nitrogen plus both oxygens. Explicit hydrogens are matching
context only and are excluded so masks align with the model graph.

Interpretation rules:

- coverage below 100% indicates a stale cache or a broken detection/core
  preprocessing contract;
- high AUROC with low overlap suggests good ranking but a boundary/top-k
  mismatch;
- adjacency outside a core may reflect message-passing spillover or a reference
  boundary that is narrower than the model's learned evidence.

Reports should distinguish extended detection from core localization and avoid
presenting the provider-defined core as experimentally observed causality.

## Optional self contribution

The legacy `MixConv` initializes a node from neighbour/bond messages. This can
spatially shift atom-level attribution while leaving graph classification good.
The optional `self_contribution` residual retains the central atom's projected
features.

The reported model enables it (`+experiment=paper`); the plain default keeps
it off as the ablation baseline. The corrected version-4 reference masks
separate two hypotheses:

1. reference-mask errors;
2. representation-induced attribution displacement.

Reference correction does not require retraining because graph features,
targets, model predictions, and CAM values are unchanged. Recompute
plausibility with the same checkpoint before interpreting residual displacement
or comparing a separately trained `self_contribution=true` model.

Do not compare old checkpoint results with a newly enabled architecture as if
they came from the same model.
