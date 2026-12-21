# Methodology review

Date: 2026-12-02. Scope: research method, not code design. Inputs:
`paper/outline.md`, `paper/main.tex`, `docs/methodology.md`,
`docs/decisions.md`, `code_review.md`, and the July run
`logs/analyze/runs/2026-07-14_20-05-26-test/` (TEST below).

Items already in `code_review.md` are referenced by number, not repeated.

## 0. What I measured first

I recomputed core masks for all 1,452 test molecules and they match the
stored masks exactly. On top of the stored CAM values I computed two
reference points that the paper does not have yet.

- Random: the expected top-k overlap, k/n.
- Atom-type prior: score each atom by the training-set frequency with which
  an atom of the same type sits in that class core. Atom type is element,
  aromatic flag, degree, hydrogen count and formal charge. No model, no
  training on the molecule.

Mean over positive test pairs:

| Class | top-k CAM | top-k prior | top-k random | AUC CAM | AUC prior |
|---|---|---|---|---|---|
| halide | 0.39 | 0.995 | 0.18 | 0.855 | 0.999 |
| amine | 0.91 | 0.96 | 0.08 | 0.991 | 0.998 |
| hydroxyl | 0.99 | 0.93 | 0.11 | 0.999 | 0.994 |
| nitro | 0.99 | 0.94 | 0.22 | 0.998 | 0.995 |
| arene | 0.97 | 0.93 | 0.55 | 0.985 | 0.962 |
| amide | 0.90 | 0.78 | 0.20 | 0.972 | 0.960 |
| ester | 0.80 | 0.70 | 0.29 | 0.893 | 0.892 |
| ketone | 1.00 | 0.76 | 0.16 | 1.000 | 0.957 |
| acid | 0.99 | 0.74 | 0.24 | 0.999 | 0.942 |
| ether | 0.99 | 0.63 | 0.25 | 0.999 | 0.866 |

Single seed, exploratory. The point is the ordering, not the third decimal.

Two conclusions change the paper.

1. The classes split in two. Where the core is identifiable from atom type
   alone (halide, amine, hydroxyl, nitro, arene), the prior is at or above
   CAM, and halide is the extreme case: 0.995 against 0.39. Where the core
   needs context (ether, acid, ketone, amide, ester), CAM is clearly above
   the prior, by 0.10 to 0.36. CAM earns its place only on the second group.
2. "CAM is weak for esters" is not accurate. In 140 of 141 ester pairs the
   top CAM atom is inside the core. What CAM misses is the extent: the
   carbonyl oxygen is outside the top-k set in 120 of 178 cases, while the
   ester oxygen is never missed. Ester is an extent error. Halide is a
   location error. Keep them apart in the text.

Halide detail from the same run, useful for section 3.3 of the outline:

- The top CAM atom is a core halogen in 93 of 276 pairs (34%) and is the
  attached carbon in 171 (62%). The evidence sits one bond away.
- By context: aryl halide hit@1 is 22% (29/132), alkyl 44% (64/144).
  By element: Cl 26% (n=186), F 30% (n=27), Br 67% (n=43), I 3/3.
- For single-halogen molecules (k=1, n=114) hit@1 is 0.40, the same as the
  class mean, so a hard top-k is not the cause.
- Geminal halogens do not explain it either (39% with, 32% without).
- Hydroxyl is also a terminal one-atom core and reaches 0.997.

## 1. Priority one, before submission

### 1.1 Put trivial baselines next to every CAM number

Why it matters to a reviewer: 0.39 and 0.99 mean nothing without a
reference. Chance alone moves between 0.08 and 0.55 across these classes,
so the per-class profile in Table 2 is partly a property of the class, not
of CAM.

What to do: report random, atom-type prior and a degree heuristic as rows in
the per-class table and in the method comparison. Report the gain over the
best trivial baseline, or a chance-corrected score (x - c) / (1 - c). Say in
the text that for halide and amine the localization task is solvable from
atom identity, so CAM has no advantage to demonstrate there.

Cost: low. No retraining, no new runs. The baselines are a few lines on the
stored CAM file and the training labels.

### 1.2 Fix the metric set before the seed runs

Why it matters: the molecule label says the group is present. Top-k with
k equal to the core size asks a harder question: find every instance and the
full extent. Three questions are mixed into one number. With ten classes and
four near-identical columns, a reviewer can read the metric choice as made
after seeing the results.

What to do: declare the primary metrics in advance.

- hit@1, the top-scoring atom is in the core. This is the "found it"
  question and it has a clean chance level.
- Average precision on raw scores, threshold free.
- Positive attribution mass inside the core, which does not depend on k.
  This is the extent question and it is what separates ester from halide.

Keep top-k overlap and ROC-AUC as secondary, and drop three of the four
identical hard columns (code review 1.8). Give the chance level for each
metric and class.

Cost: low.

### 1.3 Seeds, and attribution variance as a result in itself

Why it matters: one seed is the first thing a reviewer will name. There is a
stronger reason here. With sum pooling and a three-bond receptive field, a
halogen and its attached carbon carry the same information about the label.
The loss is indifferent to which of the two holds the evidence, so that
split is not identified by the training objective. It can move with the seed
while classification stays at F1 0.995.

What to do: five seeds of the paper model, after the early-stopping fix
(code review 1.5). Report mean and standard deviation per class for both
classification and localization. Then add a cross-seed agreement measure:
Spearman correlation of atom scores between seed pairs, for the same
molecule and class, averaged per class. The prediction to state in advance
is that halide and ester agreement is low while their classification is
stable. If that holds, you have a result that is stronger than the halide
case alone: equal accuracy, unstable explanation.

Cost: medium. Five training runs plus analysis. This is the main compute
item in the paper.

### 1.4 Statistics: unit of analysis, intervals, comparisons

Why it matters: pairs are not independent. One molecule contributes up to
ten pairs, and a molecule with three halogens contributes three correlated
atoms. Treating 2,881 pairs as 2,881 independent observations gives
intervals that are too narrow. Three classes have fewer than 150 test pairs.

What to do:

- Bootstrap over molecules, not pairs, about 2,000 resamples, 95% percentile
  interval. This is a cluster bootstrap and it is the correct unit.
- For method and ablation comparisons, compute the paired difference on the
  same molecules and bootstrap the difference. Report the interval of the
  difference, not two overlapping intervals.
- Keep the two variance sources separate: seed standard deviation is model
  variance, the bootstrap interval is test-sample variance. Do not pool them.
- Prefer intervals to a table of per-class p-values. If you want one test,
  pre-declare it: the change in halide hit@1 between depth 1 and depth 3.

Cost: low.

### 1.5 Split exploration from confirmation

Why it matters: the halide analysis in the outline, and the numbers in
section 0 above, were computed on the test set. Hypotheses generated on test
and then confirmed on test is the weakest form of the argument, and it is
avoidable at almost no cost.

What to do: move the exploratory work to validation. Write down the
predictions. Then compute them once on test and report them as confirmation.
Where that is not practical, label the section as post hoc in the text. Say
which numbers were used to form the hypothesis.

Cost: low. Validation analysis already runs.

### 1.6 Turn the halide story into hypotheses that can fail

Why it matters: the outline lists four candidate causes and admits the story
stays a hypothesis. A reviewer accepts that only if each candidate has a
prediction and a test. Two of the four are already settled by the numbers in
section 0.

| Hypothesis | Prediction | Test | Status now |
|---|---|---|---|
| Message passing moves halogen evidence to the carbon | hit@1 rises as depth falls; masking the halogen still drops the logit | depth ablation 0/1/2/3 (code review 4.3), plus occlusion on the July checkpoint | open, this is the main test |
| Terminal degree-one atoms lose their evidence | every terminal one-atom core fails | compare with hydroxyl | weak: hydroxyl is terminal and reaches 0.997 |
| One-atom cores make top-k unforgiving | hit@1 high when k=1 | stratify by k | rejected: k=1 gives 0.40 |
| Halogen element matters | hit@1 ordered by element | stratify | partly supported: Br and I above Cl and F, but n is small |

What to do: run the depth ablation with `num_layers=0`, which gives a
one-hop model, as the clean test of the first hypothesis. Add a single
occlusion check on the existing checkpoint: zero the halogen node features
and record the logit drop. If the logit collapses while the halogen CAM is
low, the evidence is genuinely on the carbon and CAM is reporting the
representation correctly. That reframes the finding from "CAM fails" to
"CAM reports a displaced representation", which is a more defensible claim
and matches the `self_contribution` ablation you already planned.

Also report the aryl against alkyl split. A 22% against 44% gap is a
mechanistic hint: aromatic rings pull more message-passing mass.

Cost: low for occlusion on the existing checkpoint, medium for the depth
ablation, which needs training runs.

### 1.7 Say what the ground truth is, and test the boundary

Why it matters: the core masks are the paper's ground truth, and they are a
provider annotation choice. The amine core is one nitrogen, the nitro core is
nitrogen plus two oxygens, the ester core is five atoms. A reviewer will ask
whether low scores measure the model or the annotation. The ester result
makes this concrete: CAM puts little mass on the carbonyl oxygen, and it is
arguable whether that oxygen belongs in a minimal evidence set.

What to do:

- State the core definitions in the paper, as a table, with the sizes.
- Add one alternative reference for sensitivity: a minimal core (the atom or
  bond that distinguishes the group) and a dilated core (core plus one bond).
  Report the main metrics under all three. If the class ordering is stable,
  say so, and the annotation objection is closed in one paragraph.
- Keep the known gate defect in the text or fix it first: the core gate
  accepts a core that shares any atom with a detection match, which puts an
  ester or acid carbonyl into the ketone mask in 8 training and 1 validation
  molecules (code review 1.3). Test is unaffected, so this is a disclosure
  item, not a blocker.

Cost: low to medium. The dilated mask is a graph operation. The minimal core
needs ten SMARTS written by hand.

## 2. Priority two, strengthens the paper

### 2.1 Method comparison with a stated purpose

Why it matters: without other methods the CAM numbers have no reference
point, as the outline says. But a table of five methods by ten classes with
no hypothesis is a benchmark without a question.

What to do: state what the comparison is for. The useful question is whether
the halide displacement is a property of CAM or of the representation.
Gradient methods act on input features, so they can put evidence back on the
halogen even when the embedding has moved it. If gradient based methods
reach high halide hit@1 on the same checkpoint, the cause is CAM's
dependence on the final embedding. If they fail too, the cause is the
representation. That single contrast is worth more than the full grid.
Include the random and atom-type baselines in the same table.

Cost: medium, and code review 4.1 has the design.

### 2.2 Fidelity on the classes where it decides something

Why it matters: the paper measures plausibility and must not be read as
causality. One fidelity experiment closes that gap.

What to do: do not run deletion curves for all ten classes. Run them where
plausibility and the baselines disagree: halide, ester, amide. Zero the node
features of the top-k atoms, record the probability drop, and compare with
deleting the reference atoms. For halide the informative comparison is
deleting the halogen against deleting its carbon.

Cost: low if the perturbation policy is one function (code review 4.2).

### 2.3 Fix the data provenance gap

Why it matters: this is the item most likely to produce a desk rejection or
a reviewer demand. The repository does not record where the AMES SMILES came
from, which curation was applied, or how the split was made. A JCIM reviewer
will ask for the source, the licence and the duplicate and salt handling.

What to do: write the provenance section from the original source, with
citation, version and licence, and state the split procedure and its seed. If
the split cannot be reconstructed, say that it was supplied, and support the
in-distribution claim with the measured overlap statistics you already have.

Cost: low in compute, but it needs the original records.

### 2.4 Report the stereoisomer overlap honestly, and keep it small

Why it matters: 164 of 1,452 test molecules share a stereo-free SMILES with
a training molecule and have identical labels. For a label that ignores
stereochemistry this is near duplication, and a reviewer will see it.

What to do: keep the current plan, which is to flag and report the
no-overlap subset. Report the effect size, below 0.001 macro F1 on the July
checkpoint, and state that labels are stereochemistry independent, so the
leak is label-level duplication rather than information the model could not
have had. A re-split is not worth a retraining cycle unless a reviewer asks.

Cost: none beyond what exists.

## 3. Priority three, only if cheap

- Per-class counts and the SMARTS table in the supporting information. Both
  are exports, and a reviewer needs them to judge the class imbalance.
- Validation-selected thresholds as a labelled secondary analysis. The fixed
  0.5 threshold stays the baseline. This matters little because ranking is
  already strong.
- Embedding width ablation. It answers no question that is open now. Skip it
  unless a reviewer asks.
- Scaffold split. It answers a different question than the paper asks, and it
  needs a retraining cycle. Keep it in limitations.

## 4. Framing that follows from the above

The current one-line claim is that a correct prediction does not imply a
correct localization. That holds, but the baselines sharpen it, and they also
constrain it.

A more defensible claim: when labels come from SMARTS, atom-level ground
truth is known, so CAM can be scored directly. CAM localizes well where the
core needs chemical context and poorly where the core is a single atom whose
identity already gives the label away. In the second case a model-free
atom-type baseline beats CAM, which shows that high plausibility can be easy
and low plausibility can reflect a displaced representation rather than a
broken attribution method.

That version survives the reviewer question "compared to what". It also
makes the halide case the centre of the paper rather than an anomaly, and it
gives the ablations a purpose beyond completeness.

## 5. What this costs, in order

1. Baselines, metric set, cluster bootstrap, halide stratification tables.
   No new runs. One analysis pass.
2. Occlusion check on the July checkpoint. No new runs.
3. Alternative reference masks for the sensitivity check. No new runs.
4. Five seeds of the paper model, plus cross-seed agreement. Training.
5. Depth ablation 0 to 3 layers, and `self_contribution` on and off.
   Training. This is what makes the halide explanation more than a
   hypothesis.
6. Other attribution methods, limited to the CAM against gradient contrast.
7. Fidelity on three classes.

Items 1 to 3 change the paper's claims and need no compute. Do them first.
