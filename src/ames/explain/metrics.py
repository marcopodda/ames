import numpy as np
from sklearn.metrics import roc_auc_score

from torch_geometric.data import Batch
from ames.explain.utils import get_matching_atoms, SMARTS


SMARTS_NAMES = list(SMARTS.keys())


def compute_true_mask(G):
    is_batch = isinstance(G, Batch)

    targets = G.y[0] if is_batch else G.y  # type: ignore
    targets = targets.int().tolist()

    smiles = G.smiles[0] if is_batch else G.smiles  # type: ignore

    masks = {}
    for i, target in enumerate(targets):
        if target == 1:
            mask = np.zeros(G.num_nodes)
            query = SMARTS[SMARTS_NAMES[i]]
            atoms = get_matching_atoms(smiles, query)
            mask[atoms] = 1
            masks[i] = mask

    return masks


def normalize(array):
    return (array - array.min()) / (array.max() - array.min())


def compute_pred_mask(true_mask, importances):
    if true_mask == {}:
        return {}

    masks = {}
    for index in true_mask:
        imp = normalize(importances[:, index].cpu().numpy())
        masks[index] = imp

    return masks


def plausibility(pred_mask, true_mask):
    if pred_mask == {} or true_mask == {}:
        return np.nan

    scores = [roc_auc_score(tm, pm, labels=[0, 1]) for pm, tm in zip(pred_mask.values(), true_mask.values())]
    if scores == []:
        return np.nan

    return np.mean(scores, where=~np.isnan(scores))  # type: ignore


def dataset_plausibility(pred_masks, true_masks):
    scores = [plausibility(pm, tm) for pm, tm in zip(pred_masks, true_masks)]
    scores = [s for s in scores if not np.isnan(s)]

    if scores == []:
        return np.nan

    return np.mean(scores, where=~np.isnan(scores))  # type: ignore
