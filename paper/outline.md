# JCIM paper outline (draft for approval)

Date: 2026-12-01. Source: linked folder `/home/user/code/ames`.
Evidence paths below are relative to the repo root. Abbreviations:
`TEST` = `logs/analyze/runs/paper-<job>-test/`,
`VAL` = `logs/analyze/runs/paper-<job>-validation/`,
`TRAIN` = `logs/train/multiruns/paper/<job>/`, where `<job>` is the paper model
(readout=all, depth 2) from `scripts/run_experiments.sh`.

Tags: **[HAVE]** evidence exists now. **[NEW]** needs a new analysis on the
existing checkpoint (no retraining). **[LATER]** needs new runs (other
attribution methods, ablations, seeds). **[CHECK]** claim must be verified
before drafting.

## 0. Decisions (Marco, 2026-12-01)

- Keep `sn-jnl` (intended format).
- Keep the results as they are; no new analyses for now. Items tagged [NEW]
  stay as TODOs in `main.tex`.
- Report plausibility for all positive labels and for correctly classified
  labels only.
- Shape the paper around the results, as a technical report with paper
  framing. Novelty is out of scope for now.

## Corrections to the first outline

- The summary values in `TEST/explanation.txt` (ROC-AUC 0.974, F1 0.904)
  are **pair means**, not class macros. Class macro (test, all pairs):
  ROC-AUC 0.969, AP 0.941, F1 0.893. The draft reports both.
- Missed positives: 41 of 2,881 on test (not 36); 16 of 1,466 on validation.
- Receptive field is 3 bonds (MixConv + 2 GIN), not 2.

## Working title and framing

"Exact class activation maps for molecular graph neural networks: an
evaluation against rule-based atom references"

One-line claim: when labels come from SMARTS, the atom-level ground truth is
known, so we can measure where CAM puts evidence. A correct prediction does
not imply a correct localization (halide is the clear case).

Not a claim: that the GNN is a useful functional-group detector. A SMARTS
matcher already does this perfectly.

## Abstract (stub, write last)

Problem, setup (10 groups, SMARTS core masks, exact CAM), headline numbers,
halide finding, what other methods and ablations add.

## 1. Introduction

| Claim | Evidence | Status |
|---|---|---|
| XAI for molecular GNNs is hard to judge without atom ground truth | literature | [CHECK] citations |
| SMARTS-defined tasks give exact atom references (Sanchez-Lengeling 2020; McCloskey 2019) | literature | [CHECK] citations |
| Report contents: masks, per-class plausibility, halide case | Sections 2.2, 3.2, 3.3 | [HAVE] |

## 2. Methods

### 2.1 Data and labels
- 7,255 molecules, split 5,078 / 725 / 1,452; 10 labels, multilabel.
  Evidence: `data/ames/raw/*.csv`, `TEST/overview.json` (1,452 test).
- Random split, no exact or canonical SMILES overlap. Evidence:
  `docs/methodology.md`, `docs/decisions.md`.
- **[CHECK]** source of the AMES SMILES and of the provider SMARTS, salt and
  duplicate handling, how the split was made. Repo does not document this.
- Table S1: per-class counts per split. **[NEW]** (simple count).

### 2.2 Atom reference masks
- Extended SMARTS (with explicit H) reproduce every label; core SMARTS give
  heavy-atom masks; core match gated by an extended match. Evidence:
  `docs/methodology.md`, `docs/decisions.md`.
- Coverage 100% for all classes, test and validation. Evidence:
  `TEST/explanation.txt`, `VAL/explanation.txt`, `TEST/overview.json`
  (`mask_coverage: 1.0`).
- State plainly: core masks are an annotation choice, not causal truth
  (example: amine core = N only; nitro core = N + 2 O).
- Table S2: full extended and core SMARTS list. **[NEW]** export from code.

### 2.3 Model
- Linear atom and bond encoders, MixConv (node + bond messages,
  `self_contribution=true`), 2 GIN layers, dim 64, readout over every atom
  view (atom encoding, MixConv output, each GIN output), sum pooling, linear
  head. 22 node / 8 bond features. Evidence:
  `TRAIN/.hydra/config.yaml`, `TEST/provenance.json`, `docs/architecture.md`.
- Training: BCE, Adam lr 5e-3, ReduceLROnPlateau on `val/loss`, checkpoint
  and early stop on macro `val/f1` (patience 8), 100 epochs max, five
  seeds from 1234, 16-mixed, `deterministic: false`. Evidence: config above.
- Hyperparameters are config defaults, not tuned.

### 2.4 Attribution methods
- 2.4.1 CAM: `s_{i,c} = h_i W_c^T`; logit_c = sum_i s_{i,c} + b_c (sum
  pooling makes this exact). Bias not spread over atoms
  (`distribute_bias: false`, `TEST/provenance.json`).
  **[CHECK]** report the max reconstruction error on test; confirm a test in
  `tests/test_model_contracts.py` covers it.
- 2.4.2 to 2.4.n: other methods. **[LATER]** placeholder (gradient x input,
  Integrated Gradients, GNNExplainer, random and atom-type baselines).

### 2.5 Evaluation metrics
- Plausibility per positive (molecule, class) pair: atom ROC-AUC and AP on
  raw scores; top-k precision/recall/F1/Jaccard with k = reference size (so
  P = R = F1 per pair). Macro over classes. Evidence: `docs/methodology.md`,
  `tests/test_explain_metrics.py`.
- Note in text: pairs include positives the model misclassified (41 of 2,881
  on test). Decided: report both sets.
- Fidelity, faithfulness, stability: code exists, no dataset run. **[LATER]**
  slot. Plausibility alone does not show the model uses those atoms.
- Statistics: bootstrap 95% CI over molecules. **[NEW]**. Seed spread
  **[LATER]**.

### 2.6 Implementation and reproducibility
- Hydra, `uv.lock`, provenance SHA256 of checkpoint and processed data.
  Evidence: `TEST/provenance.json`.

## 3. Results and Discussion

### 3.1 The classifier reproduces the SMARTS labels (sanity check only)
- Test macro F1 0.985, precision 0.995, recall 0.976; validation F1 0.988.
  Weakest: amides F1 0.942 (recall 0.897), esters 0.967. Evidence:
  `TEST/classification.txt`, `VAL/classification.txt`.
- AUROC / AP: from `TRAIN/csv/metrics.csv` test row. **[CHECK]** that row
  uses the best ckpt.
- **Table 1** (or move to SI): per-class classification, test.
- Keep to one paragraph. Lead with F1 and AP, not accuracy.

### 3.2 CAM localizes most groups, unevenly
- Test macro atom ROC-AUC 0.974, AP 0.941, top-k F1 0.904; validation
  0.971 / - / 0.904. Evidence: `TEST/explanation.txt`,
  `TEST/explanation_metrics.csv` (AP computed from per-pair rows; the text
  report omits AP), `VAL/explanation.txt`.
- Near perfect (ROC-AUC >= 0.998, F1 >= 0.99): ketone, ether, carboxylic
  acid, nitro, hydroxyl. Good: arene 0.985 / 0.967, amine 0.991 / 0.909,
  amide 0.972 / 0.900. Weak: ester 0.893 / 0.802, **halide 0.855 / 0.390
  (AP 0.645)**.
- Test and validation agree per class (largest gap: ester ROC-AUC 0.893 vs
  0.870).
- **Table 2**: per-class ROC-AUC, AP, top-k F1, Jaccard, mean reference size,
  test (validation in SI).
- **Figure 2**: per-class dot plot, ROC-AUC and F1, test and validation,
  with bootstrap CI. **[NEW]** for CI.

### 3.3 Correct prediction, wrong atoms: the halide case
- Halide classification F1 0.995 but CAM top-k F1 0.390. Evidence: both
  `TEST/*.txt`.
- Distribution is bimodal: of 276 halide pairs, 138 have F1 = 0 and 80 have
  F1 = 1. Reference size: 1 atom in 114 pairs, 2 in 83. Evidence:
  `TEST/explanation_metrics.csv` (computed for this outline).
- ROC-AUC 0.855 with F1 0.39 means the halogen often ranks high but not
  first: likely a neighbour (the attached carbon) takes the top score.
  **[NEW]** test this: share of top-1 atoms that are first neighbours of the
  core; attribution mass inside core vs 1-hop shell vs rest, per class.
  Source: `TEST/cam_values.npz` + masks.
- Candidate causes to separate: (i) message passing moves halogen
  information to the carbon (receptive field 2 hops); (ii) terminal atoms
  with degree 1; (iii) one-atom references make top-k unforgiving;
  (iv) halogen type (F vs Cl vs Br vs I). **[NEW]** for (ii) to (iv);
  (i) needs the depth ablation **[LATER]**.
- Esters: same analysis; core size about 5 atoms, so boundary mismatch is
  the first suspect.
- **Figure 3**: example molecules, CAM vs core mask: one success, one
  halide F1 = 0, one ester. Source: `notebooks/molecule_explanation.ipynb`.
- **Figure 4**: attribution mass by distance from core (0, 1, 2+ hops), per
  class. **[NEW]**
- Critique: without (i) tested by ablation, the halide story stays a
  hypothesis. Say so in text.

### 3.4 Comparison with other attribution methods [LATER]
- Slot for Table 3 (methods x classes, ROC-AUC / AP / F1) and a random and
  atom-type baseline. Without this section the CAM numbers have no reference
  point. A reviewer will ask for it.

### 3.5 Ablations [LATER]
- `self_contribution` on vs off (same seeds); GIN depth 1 / 2 / 3; embedding
  width. Main expected link: depth vs halide spillover.
- Seeds: at least 5, mean and SD for Tables 1 and 2.

### 3.6 Fidelity and faithfulness [LATER]
- Deletion / insertion of top-k atoms vs prediction change.

### 3.7 Limitations
- One model, one seed (until 3.5). Random split, in-distribution only.
  Core masks are an annotation choice. Plausibility is not causality.
  Task is easy by construction, so results may not carry over to tasks with
  unknown ground truth (for example the Ames mutagenicity label itself).

## 4. Conclusions
- Restate halide finding and what the method comparison shows. Stub.

## Back matter
- Data and Software Availability: code and data archive with DOI
  **[CHECK]** licence of the AMES data and provider SMARTS.
- Supporting Information: S1 counts, S2 SMARTS, S3 validation tables,
  S4 training curves (`TRAIN/csv/metrics.csv`), S5 misclassified molecules
  (`TEST/errors.csv`, 52 rows).
- TOC graphic: same as Figure 1.
- **Figure 1**: workflow schematic (SMILES -> graph -> GNN -> CAM, and
  SMILES -> SMARTS -> core mask, both into the metrics). **[NEW]** drawing.

## Open items in the draft
1. One seed, no CIs (Figure 2 CIs are a TODO).
2. Plausibility only.
3. Halide causes are hypotheses until the depth ablation exists.
4. Data provenance undocumented.
5. Figures 2 and 3 are placeholders.
