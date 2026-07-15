# Methodology and interpretation

## Scope of the task

The model detects functional groups for molecules drawn from the AMES data
distribution. The existing split has no exact or canonical-SMILES overlap and
similar class prevalences across train, validation, and test. It is not a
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
causal explanations. Query atoms define the evaluated boundary: contextual
attachment atoms included by a query are treated as part of the reference even
if a chemist would describe a narrower functional group.

Current measured positive-label mask coverage is especially incomplete for:

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| Amine | 28.7% | 26.9% | 35.5% |
| Carboxylic amide | 18.7% | 14.0% | 17.1% |

Most other classes are approximately fully covered in the current caches.
These figures describe the present SMARTS and must be recomputed after the
chemist-provided corrections.

Interpretation rules:

- low coverage points first to label/query inconsistency;
- high AUROC with low overlap suggests good ranking but a boundary/top-k
  mismatch;
- a positive label with an empty mask is an annotation-query failure, not proof
  that the label or model is wrong;
- nitro disagreement may reflect whether the attachment carbon belongs in the
  reference, in addition to model localization;
- implicit hydrogens and substitution/charge/resonance forms are important when
  auditing amine, amide, and nitro patterns.

Reports should say “probable SMARTS inconsistency” or “requires chemical audit,”
not make final chemical adjudications.

## Optional self contribution

The legacy `MixConv` initializes a node from neighbour/bond messages. This can
spatially shift atom-level attribution while leaving graph classification good.
The optional `self_contribution` residual retains the central atom's projected
features.

It remains disabled by default while corrected SMARTS are pending. This keeps
two hypotheses separable:

1. reference-mask errors;
2. representation-induced attribution displacement.

After corrected SMARTS arrive:

1. replace the patterns and bump the dataset cache version;
2. recompute coverage and plausibility using the legacy model;
3. inspect whether residual mismatches are systematically displaced;
4. only then train and compare `self_contribution=true`.

Do not compare old checkpoint results with a newly enabled architecture as if
they came from the same model.
