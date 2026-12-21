"""Dataset-wide evaluation and plain-text reporting helpers.

Evaluation has two steps. ``run_model`` makes one model pass and returns
row-level artifacts: predictions, packed CAM values, and one explanation row
per molecule/class pair. ``summarize`` turns those rows into per-class tables
and an overview, for all molecules or for a subset. The scoring step does not
depend on how atom scores were produced.
"""

from math import isfinite
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from tabulate import tabulate
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_add_pool

from ames import settings
from ames.explain.metrics import PLAUSIBILITY_METRICS, plausibility_metrics
from ames.modules.conv import classify_logits

# Hard top-k metrics use k = reference size, so precision = recall = F1 for
# every pair and Jaccard = F1 / (2 - F1). Reports show the F1 value once.
SUMMARY_EXPLANATION_METRICS = ("roc_auc", "average_precision", "f1")


def resolve_device(device=None) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def run_model(model, dataset, *, batch_size=512, device=None, distribute_bias=False):
    """Run one model pass and return predictions, CAM data, rows, and timing.

    Explanation rows exist for every molecule/class pair. Plausibility values
    are present only for positive labels with a non-empty core mask.
    """
    started = perf_counter()
    device = resolve_device(device)
    model = model.to(device).eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )
    targets, predictions, logits_values, probabilities = [], [], [], []
    smiles, cam_values, cam_masks, explanation_rows = [], [], [], []
    cam_offsets = [0]
    inference_seconds = 0.0

    with torch.inference_mode():
        for batch in loader:
            batch = batch.to(device, non_blocking=device.type == "cuda")
            _synchronize(device)
            inference_started = perf_counter()
            net = model.mpnet
            embeddings = net.get_node_embeddings(batch.x, batch.edge_index, batch.edge_attr)
            importances = embeddings @ net.out.weight.t()
            logits = global_add_pool(importances, batch.batch) + net.out.bias
            if distribute_bias:
                counts = torch.bincount(batch.batch)
                importances = importances + net.out.bias / counts[batch.batch, None]
            _synchronize(device)
            inference_seconds += perf_counter() - inference_started

            batch_targets = batch.y.detach().cpu().numpy()
            batch_logits = logits.detach().cpu().numpy()
            batch_probabilities = torch.sigmoid(logits).detach().cpu().numpy()
            batch_predictions = classify_logits(logits).int().cpu().numpy()
            targets.append(batch_targets)
            logits_values.append(batch_logits)
            probabilities.append(batch_probabilities)
            predictions.append(batch_predictions)
            molecule_offset = len(smiles)
            smiles.extend(batch.smiles)
            masks = batch.mask.detach().cpu().numpy()
            importances = importances.cpu().numpy()
            pointers = batch.ptr.detach().cpu().numpy()
            cam_values.append(importances.astype(np.float32, copy=False))
            cam_masks.append(masks.astype(bool, copy=False))
            cam_offsets.extend((pointers[1:] + cam_offsets[-1]).tolist())

            for graph_index in range(batch.num_graphs):
                start, stop = pointers[graph_index : graph_index + 2]
                explanation_rows.extend(
                    explanation_rows_for_graph(
                        molecule_index=molecule_offset + graph_index,
                        smiles=batch.smiles[graph_index],
                        mask=masks[start:stop],
                        importances=importances[start:stop],
                        target=batch_targets[graph_index],
                        prediction=batch_predictions[graph_index],
                        probability=batch_probabilities[graph_index],
                    )
                )

    targets = np.concatenate(targets).astype(int)
    predictions = np.concatenate(predictions).astype(int)
    logits_values = np.concatenate(logits_values)
    probabilities = np.concatenate(probabilities)
    prediction_table = pd.DataFrame({
        "molecule_index": np.arange(len(smiles)),
        "smiles": smiles,
    })
    for class_index, name in enumerate(settings.SMARTS_NAMES):
        prediction_table[f"target_{name}"] = targets[:, class_index]
        prediction_table[f"logit_{name}"] = logits_values[:, class_index]
        prediction_table[f"probability_{name}"] = probabilities[:, class_index]
        prediction_table[f"prediction_{name}"] = predictions[:, class_index]
    cam_data = {
        "values": np.concatenate(cam_values),
        "masks": np.concatenate(cam_masks),
        "offsets": np.asarray(cam_offsets, dtype=np.int64),
        "smiles": np.asarray(smiles),
        "class_names": np.asarray(settings.SMARTS_NAMES),
        "bias": model.mpnet.out.bias.detach().cpu().numpy().astype(np.float32),
        "distribute_bias": np.asarray(distribute_bias),
    }
    timing = {
        "device": str(device),
        "batch_size": batch_size,
        "inference_seconds": inference_seconds,
        "evaluation_seconds": perf_counter() - started,
    }
    return prediction_table, cam_data, pd.DataFrame(explanation_rows), timing


def explanation_rows_for_graph(
    *, molecule_index, smiles, mask, importances, target, prediction, probability
):
    """Return one row per class with plausibility values for eligible pairs."""
    rows = []
    for class_index, class_name in enumerate(settings.SMARTS_NAMES):
        class_mask = mask[:, class_index]
        eligible = bool(target[class_index]) and bool(class_mask.any())
        scores = (
            plausibility_metrics(class_mask, importances[:, class_index]) if eligible else {}
        )
        rows.append({
            "molecule_index": molecule_index,
            "smiles": smiles,
            "class": class_name,
            "target": int(target[class_index]),
            "prediction": int(prediction[class_index]),
            "probability": float(probability[class_index]),
            "num_atoms": len(class_mask),
            "reference_atoms": int(class_mask.sum()),
            "smarts_match": bool(class_mask.any()),
            **{name: scores.get(name, np.nan) for name in PLAUSIBILITY_METRICS},
        })
    return rows


def summarize(predictions, explanation_metrics, *, molecules=None):
    """Return the per-class table and overview for all molecules or a subset.

    ``molecules`` is an optional boolean array over ``predictions`` rows.
    Classification summaries are class macros. Explanation summaries are
    reported both as class macros and as means over molecule/class pairs.
    """
    selected = (
        np.ones(len(predictions), dtype=bool) if molecules is None else np.asarray(molecules, bool)
    )
    if selected.shape != (len(predictions),):
        raise ValueError("molecules must be a boolean array with one value per prediction row")
    chosen = predictions.loc[selected, "molecule_index"]
    predictions = predictions.loc[selected]
    details = explanation_metrics[explanation_metrics["molecule_index"].isin(chosen)]

    rows = []
    for name in settings.SMARTS_NAMES:
        target = predictions[f"target_{name}"].to_numpy(dtype=int)
        prediction = predictions[f"prediction_{name}"].to_numpy(dtype=int)
        class_rows = details[details["class"] == name]
        positive = class_rows["target"] == 1
        matched = class_rows[positive & class_rows["smarts_match"].astype(bool)]
        positives = int(target.sum())
        row = {
            "class": name.replace("_", " ").title(),
            "positives": positives,
            "smarts_matches": len(matched),
            "mask_coverage": len(matched) / positives if positives else np.nan,
            "classification_accuracy": accuracy_score(target, prediction),
            "classification_f1": f1_score(target, prediction, zero_division=0.0),
            "classification_precision": precision_score(target, prediction, zero_division=0.0),
            "classification_recall": recall_score(target, prediction, zero_division=0.0),
        }
        row.update({metric: _nanmean(matched[metric]) for metric in PLAUSIBILITY_METRICS})
        rows.append(row)
    table = pd.DataFrame(rows)

    pairs = details[(details["target"] == 1) & details["smarts_match"].astype(bool)]
    overview = {
        "molecules": int(selected.sum()),
        "positive_labels": int(table["positives"].sum()),
        "smarts_matches": int(table["smarts_matches"].sum()),
        "mask_coverage": _ratio(table["smarts_matches"].sum(), table["positives"].sum()),
        "classification_accuracy": _nanmean(table["classification_accuracy"]),
        "classification_f1": _nanmean(table["classification_f1"]),
        "classification_precision": _nanmean(table["classification_precision"]),
        "classification_recall": _nanmean(table["classification_recall"]),
    }
    for metric in SUMMARY_EXPLANATION_METRICS:
        overview[f"explanation_{metric}_class_macro"] = _nanmean(table[metric])
        overview[f"explanation_{metric}_pair_mean"] = _nanmean(pairs[metric])
    return overview, table


def evaluate_dataset(
    model,
    dataset,
    *,
    batch_size=512,
    device=None,
    distribute_bias=False,
    return_artifacts=False,
):
    """Run the model on a dataset and summarize all molecules."""
    predictions, cam_data, explanation_metrics, timing = run_model(
        model, dataset, batch_size=batch_size, device=device, distribute_bias=distribute_bias
    )
    overview, table = summarize(predictions, explanation_metrics)
    overview.update(timing)
    if return_artifacts:
        return overview, table, predictions, cam_data, explanation_metrics
    return overview, table


def format_classification_report(
    overview, table, *, partition="test", subset=None, tablefmt="rounded_grid"
):
    """Return classification results as a compact tabulated report."""
    summary = [
        ["Split", _split_label(partition, subset)],
        ["Molecules", overview["molecules"]],
        ["Positive labels", overview["positive_labels"]],
        ["F1 (macro)", _format(overview["classification_f1"])],
        ["Precision (macro)", _format(overview["classification_precision"])],
        ["Recall (macro)", _format(overview["classification_recall"])],
        ["Accuracy (macro)", _format(overview["classification_accuracy"])],
    ]
    summary.extend(_runtime_summary(overview))
    rows = [
        [
            row["class"],
            int(row["positives"]),
            _format(row["classification_f1"]),
            _format(row["classification_precision"]),
            _format(row["classification_recall"]),
            _format(row["classification_accuracy"]),
        ]
        for _, row in table.iterrows()
    ]
    return "\n".join(
        (
            "Classification performance",
            tabulate(summary, tablefmt=tablefmt),
            "",
            tabulate(
                rows,
                headers=("Functional group", "Count", "F1", "Precision", "Recall", "Accuracy"),
                tablefmt=tablefmt,
            ),
            "",
            "F1, precision, recall, and accuracy summaries are macro-averaged across "
            "classes; table values are per class. Classification uses the fixed "
            "inclusive sigmoid probability threshold of 0.5.",
        )
    )


def format_explanation_report(
    overview, table, *, partition="test", subset=None, tablefmt="rounded_grid"
):
    """Return CAM plausibility results as a compact tabulated report."""
    summary = [
        ["Split", _split_label(partition, subset)],
        ["Molecules", overview["molecules"]],
        ["Positive labels", overview["positive_labels"]],
        ["Core references", overview["smarts_matches"]],
        ["Coverage", _format_percent(overview["mask_coverage"])],
    ]
    for metric, label in (
        ("roc_auc", "ROC AUC"),
        ("average_precision", "AP"),
        ("f1", "Top-k"),
    ):
        summary.append([
            f"{label} (class macro / pair mean)",
            f'{_format(overview[f"explanation_{metric}_class_macro"])} / '
            f'{_format(overview[f"explanation_{metric}_pair_mean"])}',
        ])
    rows = [
        [
            row["class"],
            int(row["positives"]),
            int(row["smarts_matches"]),
            _format_percent(row["mask_coverage"]),
            _format(row["roc_auc"]),
            _format(row["average_precision"]),
            _format(row["f1"]),
        ]
        for _, row in table.iterrows()
    ]
    return "\n".join(
        (
            "CAM explanation plausibility",
            tabulate(summary, tablefmt=tablefmt),
            "",
            tabulate(
                rows,
                headers=(
                    "Functional group",
                    "Count",
                    "Core reference",
                    "Coverage",
                    "ROC AUC",
                    "AP",
                    "Top-k",
                ),
                tablefmt=tablefmt,
            ),
            "",
            "Explanation values average molecule-level scores within each class and "
            "include only positive labels with a non-empty provider-defined core "
            "mask. Coverage is the percentage of positive examples with at least "
            "one heavy-atom core reference. Class macro weights each class equally; "
            "pair mean weights each molecule/class pair equally. Top-k selects as "
            "many atoms as the reference holds (ties broken by atom index), so "
            "top-k precision, recall, and F1 are the same value.",
        )
    )


def _split_label(partition, subset):
    return partition if subset is None else f"{partition} ({subset})"


def _nanmean(values):
    values = np.asarray(values, dtype=float)
    return float(np.nanmean(values)) if values.size and np.isfinite(values).any() else np.nan


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else np.nan


def _format(value):
    return f"{value:.3f}" if isfinite(value) else "—"


def _format_percent(value):
    return f"{100 * value:.1f}%" if isfinite(value) else "—"


def _runtime_summary(overview):
    if "evaluation_seconds" not in overview:
        return []
    return [
        ["Device", overview["device"]],
        ["Evaluation time", f'{overview["evaluation_seconds"]:.2f} s'],
    ]


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
