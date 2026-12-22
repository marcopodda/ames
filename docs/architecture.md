# Architecture and contracts

## System outline

```text
CSV + SMILES
  -> RDKit molecule
  -> PyG graph + multilabel target + SMARTS atom mask
  -> MixConv + repeated GINConv
  -> sum-pooled graph embedding
  -> linear ten-label logits
  -> classification metrics and CAM decomposition
```

Reusable code lives in `src/ames`; notebooks are thin experiment clients.
`ames.analysis` owns molecule visualization/export, dataset tables, diagnostic
reports, and single-graph batching. Browser-dependent
code is isolated in `ames.analysis.visualization`; importing the package does
not invoke external tools.

`ames.analyze` is the Hydra application layer over these helpers. It requires an
explicit checkpoint and owns dataset-report artifact and provenance writing;
the analysis modules remain usable independently from notebooks or Hydra.

## Ordered label contract

The canonical order is `settings.SMARTS_NAMES`:

```text
halide, amine, carboxylic_esters, ketone, ether,
carboxylic_acid, arene, carboxylic_amides, nitro, hydroxyl
```

This order simultaneously defines:

- raw CSV target columns;
- `Data.y` columns;
- `Data.mask` columns;
- model output logits;
- prediction CSV columns;
- metric columns, legend colours, and report labels.

Never reorder or rename one consumer alone.

## Graph contract

Each cached graph contains:

| Field | Shape/type | Meaning |
|---|---|---|
| `x` | `[atoms, 22]` float | atom features |
| `edge_index` | `[2, directed_edges]` long | both bond directions |
| `edge_attr` | `[directed_edges, 8]` float | bond features |
| `y` | `[1, 10]` float | binary functional-group labels |
| `mask` | `[atoms, 10]` integer | provider-defined core SMARTS membership |
| `smiles` | string | original row identifier |

One parsed RDKit molecule produces both graph features and masks. Targets must
be complete binary values. Unknown feature categories fail explicitly rather
than silently mapping to an “other” feature.

PyG caches are `processed/<split>-v<CACHE_VERSION>-<key>.pt`, where the key
from `preprocessing_key()` hashes the SMARTS mappings, label order, feature
vocabularies, and preprocessing source. Changes to these rebuild the cache
automatically. Bump `MolDataset.CACHE_VERSION` only for inputs outside the hash.
Old caches are not deleted automatically.

Mask construction is deliberately two-stage. RDKit temporarily adds explicit
hydrogens and applies the extended `settings.SMARTS` patterns that generated the
CSV labels. A core pattern from `settings.CORE_SMARTS` is accepted only when it
overlaps a valid extended match. Only indices belonging to the original
implicit-hydrogen molecule enter the mask. Thus hydrogens provide matching
context but never become model nodes or explanation-reference atoms.

## Model contract

Fixed structural dimensions come from source constants, not Hydra:

- node input: 22;
- edge input: 8;
- output labels: 10.

`complete_mp_params()` injects these values and rejects incompatible old
or user-supplied values. Old checkpoints that contain the correct dimensions
remain loadable.

The paper model encodes atoms and bonds linearly, `a_i = W_a x_i` and
`e_ij = W_e b_ij`, with no neighbour information. `MixConv` then aggregates
neighbour/bond messages and applies a linear transformation;
`self_contribution` adds the atom's own encoding as a parameter-free residual:

```text
node_output = transformed_neighbour_messages + a_self
```

The readout pools, per atom, the views selected by `readout`: `all` (the paper
model: atom encoding, MixConv output and every GIN output), `local` (atom
encoding and last layer) or `last` (last layer). The head is linear, so CAM is
an exact per-atom decomposition for every readout. `last` and `local` are the
ablation ladder.

Both the default model config and `config/experiment/paper.yaml` select the
paper model. `self_contribution` adds no parameters, so two architectures can
share state-dict keys: `ames-eval` and `ames-analyze` build the model from the
checkpoint's hyperparameters, and resuming training fails on a mismatch.

GIN layers do not consume edge attributes. Graph pooling is
`global_add_pool`; changing pooling changes both model behavior and the CAM
derivation.

## Classification contract

- Training loss: `BCEWithLogitsLoss`.
- Binary decision: inclusive probability 0.5, implemented as `logit >= 0`.
- Thresholded macro metrics: accuracy, F1, precision, recall.
- Raw-logit macro metrics: AUROC, average precision.
- Current `val/f1` drives checkpointing, early stopping, and Optuna.
- `ReduceLROnPlateau` monitors epoch-level `val/loss` in `min` mode; its
  patience is shorter than early stopping so a reduction can take effect.

Lightning prediction loaders are ordered train, validation, test. Persisted
analysis predictions cover only the configured partition, and row order
preserves duplicate SMILES.

## CAM conservation contract

For one graph:

```text
atom_evidence = node_embedding @ output_weight.T
sum(atom_evidence over nodes) + output_bias = graph logits
```

This identity depends on sum pooling and a linear output layer. Tests must fail
if a model change breaks it.

`cam()` accepts exactly one graph, temporarily uses evaluation mode, restores
the model's original device/training state, and returns CPU atom evidence plus
the separate output bias and logits. Bias separation is the default because a
class-level baseline is not atom-specific evidence. Set `distribute_bias=True`
to reproduce the legacy uniform allocation; in that mode the node values alone
sum to the logits.

The molecule dashboard keeps model evidence and annotation evidence visually
separate: positive CAM contributions use opacity-scaled class-coloured rings,
while an optional side-by-side RDKit SMARTS reference uses fully opaque rings
for binary atom membership. An empty supplied mask is labelled explicitly; it
must not be mistaken for an unhighlighted model explanation. The model-evidence
panel contains the molecule-level predictions, and the reference panel contains
the supplied molecule-level ground-truth labels.

## Ownership boundaries

- `datamodule`: parsing, tensors, masks, split loaders.
- `modules`: neural architecture, loss, Lightning metrics, optimizer.
- `explain`: CAM mathematics and metric scoring only.
- `train.py`: training orchestration.
- `eval.py`: checkpoint test orchestration.
- `analyze.py`: partition-level prediction, CAM, metric, and provenance export.
- `analysis`: reusable reporting, visualization, dataset evaluation, and
  exploratory checkpoint helpers.
- `notebooks`: thin exploratory callers of `ames.analysis`.
- `utils`: Hydra construction, logging, config display, and Optuna-safe task
  finalization.

Keep graph perturbation policy outside explanation scorers: deletion, zeroing,
and replacement answer different questions.
