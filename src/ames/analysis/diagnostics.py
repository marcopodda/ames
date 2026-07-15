"""Post-hoc diagnostics computed entirely from persisted analysis artifacts."""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from ames import settings


def calibration_diagnostics(run, *, bins=10):
    """Return reliability-bin observations and per-class calibration summaries."""
    rows, summaries = [], []
    for name in settings.SMARTS_NAMES:
        target = run.predictions[f"target_{name}"].to_numpy(dtype=int)
        probability = run.predictions[f"probability_{name}"].to_numpy(dtype=float)
        bin_index = np.minimum((probability * bins).astype(int), bins - 1)
        class_rows = []
        for index in range(bins):
            selected = bin_index == index
            if not selected.any():
                continue
            row = {
                "class": name,
                "bin": index,
                "count": int(selected.sum()),
                "mean_probability": float(probability[selected].mean()),
                "positive_rate": float(target[selected].mean()),
            }
            row["calibration_gap"] = abs(row["mean_probability"] - row["positive_rate"])
            rows.append(row)
            class_rows.append(row)
        summaries.append({
            "class": name,
            "count": len(target),
            "positives": int(target.sum()),
            "brier": float(np.mean((probability - target) ** 2)),
            "ece": float(
                sum(row["count"] * row["calibration_gap"] for row in class_rows)
                / len(target)
            ),
        })
    return pd.DataFrame(rows), pd.DataFrame(summaries)


def threshold_diagnostics(run, *, thresholds=None):
    """Return per-class classification metrics across probability thresholds."""
    thresholds = np.asarray(
        np.linspace(0.05, 0.95, 19) if thresholds is None else thresholds,
        dtype=float,
    )
    rows = []
    for name in settings.SMARTS_NAMES:
        target = run.predictions[f"target_{name}"].to_numpy(dtype=bool)
        probability = run.predictions[f"probability_{name}"].to_numpy(dtype=float)
        for threshold in thresholds:
            prediction = probability >= threshold
            true_positive = int((target & prediction).sum())
            false_positive = int((~target & prediction).sum())
            false_negative = int((target & ~prediction).sum())
            precision = _ratio(true_positive, true_positive + false_positive)
            recall = _ratio(true_positive, true_positive + false_negative)
            rows.append({
                "class": name,
                "threshold": float(threshold),
                "precision": precision,
                "recall": recall,
                "f1": _ratio(2 * precision * recall, precision + recall),
                "accuracy": float((target == prediction).mean()),
            })
    return pd.DataFrame(rows)


def error_diagnostics(run):
    """Add confidence semantics and summarize persisted classification errors."""
    errors = run.errors.copy()
    errors["predicted_confidence"] = np.where(
        errors["prediction"].astype(bool), errors["probability"], 1 - errors["probability"]
    )
    errors["borderline"] = errors["threshold_margin"] < 0.1
    summary = (
        errors.groupby(["class", "error"], observed=True)
        .agg(
            count=("molecule_index", "size"),
            mean_confidence=("predicted_confidence", "mean"),
            borderline=("borderline", "sum"),
        )
        .reset_index()
    )
    return errors.sort_values("predicted_confidence", ascending=False), summary


def cooccurrence_error_diagnostics(run):
    """Measure false-negative/positive rates conditional on another true label."""
    rows = []
    for predicted_name in settings.SMARTS_NAMES:
        target = run.predictions[f"target_{predicted_name}"].to_numpy(dtype=bool)
        prediction = run.predictions[f"prediction_{predicted_name}"].to_numpy(dtype=bool)
        for context_name in settings.SMARTS_NAMES:
            if context_name == predicted_name:
                continue
            context = run.predictions[f"target_{context_name}"].to_numpy(dtype=bool)
            for error, eligible, failure in (
                ("false_negative", target, ~prediction),
                ("false_positive", ~target, prediction),
            ):
                with_context = eligible & context
                without_context = eligible & ~context
                if not with_context.any() or not without_context.any():
                    continue
                with_rate = float(failure[with_context].mean())
                without_rate = float(failure[without_context].mean())
                rows.append({
                    "class": predicted_name,
                    "context_class": context_name,
                    "error": error,
                    "with_context_count": int(with_context.sum()),
                    "without_context_count": int(without_context.sum()),
                    "with_context_rate": with_rate,
                    "without_context_rate": without_rate,
                    "rate_difference": with_rate - without_rate,
                })
    return pd.DataFrame(rows).sort_values(
        "rate_difference", key=lambda values: values.abs(), ascending=False
    )


def classification_explanation_diagnostics(run):
    """Relate classification correctness to explanation plausibility."""
    details = run.explanation_metrics.copy()
    eligible = details[details["target"].astype(bool) & details["smarts_match"].astype(bool)].copy()
    eligible["classification_correct"] = eligible["target"] == eligible["prediction"]
    summary = (
        eligible.groupby(["class", "classification_correct"], observed=True)
        .agg(
            count=("molecule_index", "size"),
            mean_probability=("probability", "mean"),
            mean_roc_auc=("roc_auc", "mean"),
            mean_f1=("f1", "mean"),
            mean_jaccard=("jaccard", "mean"),
        )
        .reset_index()
    )
    return eligible, summary


def smarts_audit_candidates(run, *, high_auc=0.75, low_f1=0.5):
    """Return deterministic queues for missing masks and ranking-overlap discrepancies."""
    details = run.explanation_metrics
    missing = details[details["target"].astype(bool) & ~details["smarts_match"].astype(bool)].copy()
    missing["issue"] = "positive_label_without_smarts_match"
    discrepancy = details[
        details["target"].astype(bool)
        & details["smarts_match"].astype(bool)
        & (details["roc_auc"] >= high_auc)
        & (details["f1"] < low_f1)
    ].copy()
    discrepancy["issue"] = "high_auc_low_overlap"
    columns = [
        "molecule_index",
        "smiles",
        "class",
        "issue",
        "probability",
        "num_atoms",
        "reference_atoms",
        "roc_auc",
        "f1",
        "jaccard",
    ]
    return pd.concat([missing, discrepancy], ignore_index=True)[columns].sort_values(
        ["issue", "class", "f1"], na_position="first"
    )


def cam_diagnostics(run):
    """Quantify CAM concentration, signed evidence, and logit conservation."""
    rows = []
    distributed_bias = bool(run.cam["distribute_bias"].item())
    bias = run.cam["bias"]
    for molecule_index, prediction_row in run.predictions.iterrows():
        start, stop = run.cam["offsets"][molecule_index : molecule_index + 2]
        values = run.cam["values"][start:stop]
        for class_index, name in enumerate(settings.SMARTS_NAMES):
            target = int(prediction_row[f"target_{name}"])
            prediction = int(prediction_row[f"prediction_{name}"])
            if not (target or prediction):
                continue
            scores = values[:, class_index].astype(float)
            positive = np.clip(scores, 0, None)
            positive_mass = positive.sum()
            weights = positive / positive_mass if positive_mass else np.zeros_like(positive)
            nonzero = weights > 0
            entropy = float(-(weights[nonzero] * np.log(weights[nonzero])).sum())
            sorted_positive = np.sort(positive)[::-1]
            logit = float(prediction_row[f"logit_{name}"])
            reconstructed = float(scores.sum() + (0 if distributed_bias else bias[class_index]))
            rows.append({
                "molecule_index": molecule_index,
                "smiles": prediction_row["smiles"],
                "class": name,
                "target": target,
                "prediction": prediction,
                "num_atoms": len(scores),
                "positive_mass": float(positive_mass),
                "negative_mass": float(np.clip(-scores, 0, None).sum()),
                "top1_positive_fraction": _ratio(sorted_positive[:1].sum(), positive_mass),
                "top3_positive_fraction": _ratio(sorted_positive[:3].sum(), positive_mass),
                "effective_positive_atoms": float(np.exp(entropy)) if positive_mass else 0.0,
                "signed_atom_evidence": float(scores.sum()),
                "bias": float(bias[class_index]),
                "logit": logit,
                "reconstruction_error": abs(reconstructed - logit),
            })
    return pd.DataFrame(rows)


def compare_analysis_runs(first, second):
    """Compare predictions and CAM ranks for two aligned analysis runs."""
    _require_aligned_runs(first, second)
    rows = []
    for molecule_index in range(len(first.predictions)):
        first_start, first_stop = first.cam["offsets"][molecule_index : molecule_index + 2]
        second_start, second_stop = second.cam["offsets"][molecule_index : molecule_index + 2]
        first_cam = first.cam["values"][first_start:first_stop]
        second_cam = second.cam["values"][second_start:second_stop]
        for class_index, name in enumerate(settings.SMARTS_NAMES):
            first_row = first.predictions.iloc[molecule_index]
            second_row = second.predictions.iloc[molecule_index]
            active = any(
                int(row[f"target_{name}"]) or int(row[f"prediction_{name}"])
                for row in (first_row, second_row)
            )
            if not active:
                continue
            rows.append({
                "molecule_index": molecule_index,
                "class": name,
                "prediction_changed": int(first_row[f"prediction_{name}"])
                != int(second_row[f"prediction_{name}"]),
                "probability_difference": float(
                    second_row[f"probability_{name}"] - first_row[f"probability_{name}"]
                ),
                "cam_rank_correlation": _rank_correlation(
                    first_cam[:, class_index], second_cam[:, class_index]
                ),
            })
    details = pd.DataFrame(rows)
    summary = (
        details.groupby("class", observed=True)
        .agg(
            count=("molecule_index", "size"),
            prediction_change_rate=("prediction_changed", "mean"),
            mean_absolute_probability_change=("probability_difference", lambda x: x.abs().mean()),
            mean_cam_rank_correlation=("cam_rank_correlation", "mean"),
        )
        .reset_index()
    )
    return details, summary


def plot_calibration(calibration, *, columns=5):
    """Plot one reliability diagram per class."""
    return _small_multiples(
        calibration,
        x="mean_probability",
        y="positive_rate",
        columns=columns,
        reference=True,
        x_label="Mean probability",
        y_label="Observed rate",
    )


def plot_threshold_metric(curves, *, metric="f1", columns=5):
    """Plot a threshold diagnostic metric for every class."""
    return _small_multiples(
        curves,
        x="threshold",
        y=metric,
        columns=columns,
        reference=False,
        x_label="Threshold",
        y_label=metric.upper(),
    )


def plot_classification_explanation(summary):
    """Plot explanation F1 for correct and incorrect positive classifications."""
    pivot = summary.pivot(
        index="class", columns="classification_correct", values="mean_f1"
    ).reindex(columns=[False, True])
    axes = pivot.rename(columns={False: "Incorrect", True: "Correct"}).plot.bar(
        figsize=(11, 4.8), color=("#d95f5f", "#3978a8"), width=0.78
    )
    axes.set(xlabel="Functional group", ylabel="Mean explanation F1", ylim=(0, 1))
    axes.legend(title="Classification")
    axes.figure.tight_layout()
    return axes.figure


def plot_cam_concentration(cam_table):
    """Plot median positive-evidence concentration and effective atom count."""
    summary = cam_table.groupby("class", observed=True).agg(
        top3_fraction=("top3_positive_fraction", "median"),
        effective_atoms=("effective_positive_atoms", "median"),
    )
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    summary["top3_fraction"].plot.bar(ax=axes[0], color="#3978a8")
    summary["effective_atoms"].plot.bar(ax=axes[1], color="#d98b3f")
    axes[0].set(ylabel="Median positive mass in top 3 atoms", xlabel="", ylim=(0, 1))
    axes[1].set(ylabel="Median effective positive atoms", xlabel="")
    figure.tight_layout()
    return figure


def _small_multiples(data, *, x, y, columns, reference, x_label, y_label):
    classes = list(settings.SMARTS_NAMES)
    rows = int(np.ceil(len(classes) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(3 * columns, 2.8 * rows), squeeze=False)
    for axis, name in zip(axes.flat, classes, strict=False):
        values = data[data["class"] == name]
        axis.plot(values[x], values[y], marker="o", markersize=3, color="#3978a8")
        if reference:
            axis.plot((0, 1), (0, 1), linestyle="--", linewidth=1, color="#89939d")
        axis.set(title=name.replace("_", " ").title(), xlim=(0, 1), ylim=(0, 1))
        axis.set_xlabel(x_label)
        axis.set_ylabel(y_label)
        axis.grid(alpha=0.18)
    for axis in axes.flat[len(classes) :]:
        axis.remove()
    figure.tight_layout()
    return figure


def _require_aligned_runs(first, second):
    if len(first.predictions) != len(second.predictions):
        raise ValueError("analysis runs contain different numbers of molecules")
    if not first.predictions["smiles"].equals(second.predictions["smiles"]):
        raise ValueError("analysis runs are not row-aligned by SMILES")
    if not np.array_equal(first.cam["offsets"], second.cam["offsets"]):
        raise ValueError("analysis runs have different molecular graph sizes")


def _rank_correlation(first, second):
    first_rank = pd.Series(first).rank(method="average").to_numpy()
    second_rank = pd.Series(second).rank(method="average").to_numpy()
    if np.std(first_rank) == 0 or np.std(second_rank) == 0:
        return np.nan
    return float(np.corrcoef(first_rank, second_rank)[0, 1])


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else 0.0
