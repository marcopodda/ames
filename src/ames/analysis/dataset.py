"""Dataset-wide evaluation and plain-text reporting helpers."""

import hashlib
import json
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from tabulate import tabulate
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_add_pool

from ames import settings
from ames.explain import metrics as metrics_module
from ames.explain.metrics import PLAUSIBILITY_METRICS, plausibility_metrics
from ames.modules.conv import classify_logits


def evaluate_dataset(
    model,
    dataset,
    *,
    batch_size=512,
    device=None,
    distribute_bias=False,
    cache_path=None,
    return_artifacts=False,
):
    """Evaluate classification and CAM plausibility with one model pass per batch.

    Explanation metrics are averaged over positive molecule/output pairs with a
    non-empty SMARTS mask. ``mask_coverage`` is therefore required context: low
    coverage points to the annotation SMARTS before it points to CAM.
    """
    started = perf_counter()
    device = torch.device(
        "cuda" if device is None and torch.cuda.is_available() else device or "cpu"
    )
    cache_path = Path(cache_path) if cache_path is not None else None
    cache_key = _evaluation_cache_key(model, dataset, device, distribute_bias)
    if cache_path is not None and (cached := _load_cached_results(cache_path, cache_key)):
        overview, table, prediction_table, cam_data, explanation_details = cached
        overview["computed_evaluation_seconds"] = overview.get("evaluation_seconds", np.nan)
        overview["cache_hit"] = True
        overview["cache_load_seconds"] = perf_counter() - started
        overview["evaluation_seconds"] = overview["cache_load_seconds"]
        if return_artifacts:
            return overview, table, prediction_table, cam_data, explanation_details
        return overview, table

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
    metric_sums = np.zeros((len(settings.SMARTS_NAMES), len(PLAUSIBILITY_METRICS)))
    metric_counts = np.zeros_like(metric_sums, dtype=int)
    positive_counts = np.zeros(len(settings.SMARTS_NAMES), dtype=int)
    matched_counts = np.zeros(len(settings.SMARTS_NAMES), dtype=int)
    inference_seconds = 0.0
    metrics_seconds = 0.0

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

            metrics_started = perf_counter()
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
                graph_mask = masks[start:stop]
                graph_importance = importances[start:stop]
                graph_target = batch_targets[graph_index].astype(bool)
                positive_counts += graph_target
                eligible = np.flatnonzero(graph_target & graph_mask.any(axis=0))
                graph_scores = {}
                for class_index in eligible:
                    matched_counts[class_index] += 1
                    scores = plausibility_metrics(
                        graph_mask[:, class_index], graph_importance[:, class_index]
                    )
                    graph_scores[class_index] = scores
                    values = np.asarray([scores[name] for name in PLAUSIBILITY_METRICS])
                    valid = np.isfinite(values)
                    metric_sums[class_index, valid] += values[valid]
                    metric_counts[class_index, valid] += 1
                molecule_index = molecule_offset + graph_index
                for class_index, class_name in enumerate(settings.SMARTS_NAMES):
                    scores = graph_scores.get(class_index, {})
                    explanation_rows.append({
                        "molecule_index": molecule_index,
                        "smiles": batch.smiles[graph_index],
                        "class": class_name,
                        "target": int(batch_targets[graph_index, class_index]),
                        "prediction": int(batch_predictions[graph_index, class_index]),
                        "probability": float(
                            batch_probabilities[graph_index, class_index]
                        ),
                        "num_atoms": int(stop - start),
                        "reference_atoms": int(graph_mask[:, class_index].sum()),
                        "smarts_match": bool(graph_mask[:, class_index].any()),
                        **{
                            name: scores.get(name, np.nan)
                            for name in PLAUSIBILITY_METRICS
                        },
                    })
            metrics_seconds += perf_counter() - metrics_started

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
    explanation_details = pd.DataFrame(explanation_rows)
    cam_data = {
        "values": np.concatenate(cam_values),
        "masks": np.concatenate(cam_masks),
        "offsets": np.asarray(cam_offsets, dtype=np.int64),
        "smiles": np.asarray(smiles),
        "class_names": np.asarray(settings.SMARTS_NAMES),
        "bias": model.mpnet.out.bias.detach().cpu().numpy().astype(np.float32),
        "distribute_bias": np.asarray(distribute_bias),
    }
    rows = []
    for index, name in enumerate(settings.SMARTS_NAMES):
        target, prediction = targets[:, index], predictions[:, index]
        row = {
            "class": name.replace("_", " ").title(),
            "positives": int(positive_counts[index]),
            "smarts_matches": int(matched_counts[index]),
            "mask_coverage": (
                matched_counts[index] / positive_counts[index]
                if positive_counts[index]
                else np.nan
            ),
            "classification_accuracy": accuracy_score(target, prediction),
            "classification_f1": f1_score(target, prediction, zero_division=0.0),
            "classification_precision": precision_score(target, prediction, zero_division=0.0),
            "classification_recall": recall_score(target, prediction, zero_division=0.0),
        }
        row.update({
            metric: (
                metric_sums[index, metric_index] / metric_counts[index, metric_index]
                if metric_counts[index, metric_index]
                else np.nan
            )
            for metric_index, metric in enumerate(PLAUSIBILITY_METRICS)
        })
        rows.append(row)

    table = pd.DataFrame(rows)
    overview = {
        "molecules": len(dataset),
        "positive_labels": int(positive_counts.sum()),
        "smarts_matches": int(matched_counts.sum()),
        "mask_coverage": float(matched_counts.sum() / positive_counts.sum()),
        "classification_accuracy": _nanmean(table["classification_accuracy"]),
        "classification_f1": _nanmean(table["classification_f1"]),
        "classification_precision": _nanmean(table["classification_precision"]),
        "classification_recall": _nanmean(table["classification_recall"]),
        "explanation_f1": _weighted_mean(table["f1"], table["smarts_matches"]),
        "explanation_roc_auc": _weighted_mean(table["roc_auc"], table["smarts_matches"]),
        "device": str(device),
        "batch_size": batch_size,
        "inference_seconds": inference_seconds,
        "metrics_seconds": metrics_seconds,
        "evaluation_seconds": perf_counter() - started,
        "cache_hit": False,
    }
    if cache_path is not None:
        _save_cached_results(
            cache_path,
            cache_key,
            overview,
            table,
            prediction_table,
            cam_data,
            explanation_details,
        )
    if return_artifacts:
        return overview, table, prediction_table, cam_data, explanation_details
    return overview, table


def format_classification_report(overview, table, *, partition="test", tablefmt="rounded_grid"):
    """Return classification results as a compact tabulated report."""
    summary = [
        ["Split", partition],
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


def format_explanation_report(overview, table, *, partition="test", tablefmt="rounded_grid"):
    """Return CAM plausibility results as a compact tabulated report."""
    summary = [
        ["Split", partition],
        ["Molecules", overview["molecules"]],
        ["Positive labels", overview["positive_labels"]],
        ["SMARTS matches", overview["smarts_matches"]],
        ["Coverage", _format_percent(overview["mask_coverage"])],
        ["ROC AUC", _format(overview["explanation_roc_auc"])],
        ["F1", _format(overview["explanation_f1"])],
    ]
    rows = [
        [
            row["class"],
            int(row["positives"]),
            int(row["smarts_matches"]),
            _format_percent(row["mask_coverage"]),
            _format(row["roc_auc"]),
            _format(row["f1"]),
            _format(row["precision"]),
            _format(row["recall"]),
            _format(row["jaccard"]),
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
                    "SMARTS match",
                    "Coverage",
                    "ROC AUC",
                    "F1",
                    "Precision",
                    "Recall",
                    "Jaccard",
                ),
                tablefmt=tablefmt,
            ),
            "",
            "Explanation values average molecule-level scores within each class and "
            "include only positive labels with a non-empty SMARTS mask. Coverage is "
            "the percentage of positive examples for which SMARTS matches at least "
            "one atom.",
        )
    )


def _nanmean(values):
    values = np.asarray(values, dtype=float)
    return float(np.nanmean(values)) if values.size and np.isfinite(values).any() else np.nan


def _weighted_mean(values, weights):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    valid = np.isfinite(values) & (weights > 0)
    return float(np.average(values[valid], weights=weights[valid])) if valid.any() else np.nan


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
        ["Cached", "yes" if overview.get("cache_hit") else "no"],
    ]


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _evaluation_cache_key(model, dataset, device, distribute_bias):
    digest = hashlib.sha256(b"ames-dataset-evaluation-v1")
    digest.update(Path(__file__).read_bytes())
    digest.update(Path(metrics_module.__file__).read_bytes())
    digest.update(str(device).encode())
    digest.update(str(bool(distribute_bias)).encode())
    digest.update(repr(tuple(settings.SMARTS_NAMES)).encode())

    checkpoint = getattr(model, "analysis_checkpoint_path", None)
    if checkpoint is not None and Path(checkpoint).is_file():
        path = Path(checkpoint)
        stat = path.stat()
        digest.update(f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    else:
        for name, value in model.state_dict().items():
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())

    for path in getattr(dataset, "processed_paths", ()):
        path = Path(path)
        stat = path.stat()
        digest.update(f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    digest.update(str(len(dataset)).encode())
    return digest.hexdigest()


def _load_cached_results(path, expected_key):
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if payload.get("key") != expected_key:
        return None
    overview = {
        name: np.nan if value is None else value
        for name, value in payload["overview"].items()
    }
    cam_path = _cam_cache_path(path)
    predictions_path = _cache_table_path(path, "predictions")
    explanations_path = _cache_table_path(path, "explanations")
    if not all(item.is_file() for item in (cam_path, predictions_path, explanations_path)):
        return None
    try:
        with np.load(cam_path, allow_pickle=False) as archive:
            if archive["cache_key"].item() != expected_key:
                return None
            cam_data = {
                name: archive[name].copy()
                for name in (
                    "values",
                    "masks",
                    "offsets",
                    "smiles",
                    "class_names",
                    "bias",
                    "distribute_bias",
                )
            }
    except (OSError, ValueError, KeyError):
        return None
    try:
        predictions = pd.read_parquet(predictions_path)
        explanation_details = pd.read_parquet(explanations_path)
    except (OSError, ValueError):
        return None
    return (
        overview,
        pd.DataFrame(payload["table"]),
        predictions,
        cam_data,
        explanation_details,
    )


def _save_cached_results(
    path, key, overview, table, predictions, cam_data, explanation_details
):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "key": key,
        "overview": {
            name: None if isinstance(value, float) and not isfinite(value) else value
            for name, value in overview.items()
        },
        "table": json.loads(table.to_json(orient="records")),
    }
    cam_path = _cam_cache_path(path)
    temporary_cam = cam_path.with_suffix(f"{cam_path.suffix}.tmp")
    with temporary_cam.open("wb") as handle:
        np.savez_compressed(handle, cache_key=np.asarray(key), **cam_data)
    temporary_cam.replace(cam_path)
    _write_cached_table(_cache_table_path(path, "predictions"), predictions)
    _write_cached_table(_cache_table_path(path, "explanations"), explanation_details)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def _cam_cache_path(path):
    return path.with_name(f"{path.stem}.cam.npz")


def _cache_table_path(path, name):
    return path.with_name(f"{path.stem}.{name}.parquet")


def _write_cached_table(path, table):
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    table.to_parquet(temporary, index=False)
    temporary.replace(path)
