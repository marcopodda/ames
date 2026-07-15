"""Metrics for evaluating node-level graph explanations.

The module separates human-facing plausibility from model-facing faithfulness:

* plausibility compares an attribution mask with a ground-truth node mask;
* fidelity compares predictions on the original, explanatory, and complementary
  graphs;
* faithfulness and infidelity compare attribution scores with prediction changes
  measured under perturbations.

Graph construction and perturbation are intentionally left to the caller. A
metric must not silently choose whether a node is deleted, zeroed, or replaced,
because those choices can materially change fidelity results.
"""

from collections.abc import Mapping
from typing import Literal

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray

Correlation = Literal["pearson", "spearman"]
PLAUSIBILITY_METRICS = (
    "roc_auc",
    "average_precision",
    "accuracy",
    "f1",
    "precision",
    "recall",
    "jaccard",
    "sparsity",
)


def _as_numpy(values: ArrayLike | torch.Tensor, *, name: str) -> NDArray[np.float64]:
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()

    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def _as_vector(values: ArrayLike | torch.Tensor, *, name: str) -> NDArray[np.float64]:
    vector = _as_numpy(values, name=name)
    if vector.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {vector.shape}")
    return vector


def _validate_binary_mask(mask: NDArray[np.float64], *, name: str) -> NDArray[np.int_]:
    if not np.isin(mask, (0, 1)).all():
        raise ValueError(f"{name} must be binary")
    return mask.astype(int, copy=False)


def top_k_mask(importances: ArrayLike | torch.Tensor, k: int) -> NDArray[np.int_]:
    """Return a binary mask selecting exactly the ``k`` largest importances.

    Ties are resolved by original index using a stable sort. This makes the
    cardinality contract exact and the result deterministic.
    """

    scores = _as_vector(importances, name="importances")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise TypeError("k must be an integer")
    if not 0 <= k <= scores.size:
        raise ValueError(f"k must be between 0 and {scores.size}, got {k}")

    mask = np.zeros(scores.size, dtype=int)
    if k:
        indices = np.argsort(-scores, kind="stable")[:k]
        mask[indices] = 1
    return mask


def explanation_sparsity(mask: ArrayLike | torch.Tensor) -> float:
    """Return the fraction of graph elements excluded by a binary explanation."""

    binary_mask = _validate_binary_mask(_as_vector(mask, name="mask"), name="mask")
    return float(1.0 - binary_mask.mean())


def plausibility_metrics(
    ground_truth: ArrayLike | torch.Tensor,
    importances: ArrayLike | torch.Tensor,
    *,
    target: int | None = None,
    top_k: int | None = None,
) -> dict[str, float]:
    """Compare node importances with ground-truth explanation masks.

    Inputs may be one-dimensional ``[num_nodes]`` arrays or two-dimensional
    ``[num_nodes, num_labels]`` arrays. For two-dimensional inputs, ``target``
    selects one label; when omitted, metrics are macro-averaged over labels.

    The ranking metrics use the soft importances. Hard-mask metrics select
    ``top_k`` nodes, defaulting per label to the number of positive ground-truth
    nodes. Labels with no positive ground-truth nodes are excluded from every
    macro metric: counting them as perfect accuracy but zero overlap makes the
    metrics use incompatible denominators. ROC-AUC is also undefined for an
    all-positive mask. Undefined values are reported as ``nan`` and ignored by
    macro aggregation.
    """

    expected = _as_numpy(ground_truth, name="ground_truth")
    scores = _as_numpy(importances, name="importances")
    if expected.shape != scores.shape:
        raise ValueError(
            f"ground_truth and importances must have the same shape, got {expected.shape} and {scores.shape}"
        )
    if expected.ndim not in (1, 2):
        raise ValueError(f"inputs must be one- or two-dimensional, got shape {expected.shape}")
    expected = _validate_binary_mask(expected, name="ground_truth")

    if expected.ndim == 1:
        if target is not None:
            raise ValueError("target is only valid for two-dimensional inputs")
        columns = [(expected, scores)]
    elif target is not None:
        if not 0 <= target < expected.shape[1]:
            raise IndexError(f"target must be between 0 and {expected.shape[1] - 1}")
        columns = [(expected[:, target], scores[:, target])]
    else:
        columns = [(expected[:, index], scores[:, index]) for index in range(expected.shape[1])]

    per_label = [_plausibility_for_label(mask, values, top_k=top_k) for mask, values in columns]
    return _macro_average(per_label)  # ty: ignore


def _plausibility_for_label(
    ground_truth: NDArray[np.int_],
    importances: NDArray[np.float64],
    *,
    top_k: int | None,
) -> dict[str, float]:
    has_positive = bool(ground_truth.any())
    if not has_positive:
        # An absent class has no localization task. Scoring its empty mask would
        # inflate accuracy while forcing overlap metrics to zero.
        return {name: np.nan for name in PLAUSIBILITY_METRICS}

    k = int(ground_truth.sum()) if top_k is None else top_k
    prediction = top_k_mask(importances, k)
    has_both_classes = has_positive and bool((ground_truth == 0).any())

    true_positive = int(np.dot(ground_truth, prediction))
    predicted_positive = int(prediction.sum())
    actual_positive = int(ground_truth.sum())
    union = predicted_positive + actual_positive - true_positive
    precision = true_positive / predicted_positive if predicted_positive else 0.0
    recall = true_positive / actual_positive
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    roc_auc, average_precision = _ranking_metrics(ground_truth, importances)

    return {
        "roc_auc": roc_auc if has_both_classes else np.nan,
        "average_precision": average_precision,
        "accuracy": float(np.mean(ground_truth == prediction)),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "jaccard": float(true_positive / union) if union else 0.0,
        "sparsity": float(1.0 - predicted_positive / ground_truth.size),
    }


def _ranking_metrics(ground_truth: NDArray[np.int_], importances: NDArray[np.float64]) -> tuple[float, float]:
    """Compute ROC-AUC and average precision with one stable grouped sort."""
    order = np.argsort(-importances, kind="stable")
    expected = ground_truth[order]
    scores = importances[order]
    group_ends = np.r_[np.flatnonzero(scores[1:] != scores[:-1]) + 1, scores.size]

    cumulative_positive = np.cumsum(expected)[group_ends - 1]
    cumulative_negative = group_ends - cumulative_positive
    positive_count = int(cumulative_positive[-1])
    negative_count = ground_truth.size - positive_count

    recall = cumulative_positive / positive_count
    precision = cumulative_positive / group_ends
    average_precision = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))
    if not negative_count:
        return np.nan, average_precision

    false_positive_rate = cumulative_negative / negative_count
    roc_auc = float(np.trapezoid(np.r_[0.0, recall], np.r_[0.0, false_positive_rate]))
    return roc_auc, average_precision


def _macro_average(metrics: list[Mapping[str, float]]) -> dict[str, float]:
    result = {}
    for name in metrics[0]:
        values = np.asarray([item[name] for item in metrics], dtype=float)
        result[name] = float(np.nanmean(values)) if not np.isnan(values).all() else np.nan
    return result


def fidelity_metrics(
    original_probabilities: ArrayLike | torch.Tensor,
    explanation_probabilities: ArrayLike | torch.Tensor,
    complement_probabilities: ArrayLike | torch.Tensor,
) -> dict[str, float]:
    """Compute sufficiency, comprehensiveness, and their F1-style fidelity.

    The arrays contain probabilities for the label being explained, evaluated
    at matching thresholds or instances:

    * sufficiency = ``original - explanation`` (lower is better);
    * comprehensiveness = ``original - complement`` (higher is better);
    * fidelity balances ``1 - sufficiency`` and comprehensiveness.

    Values are averaged over every input element. The two fidelity components
    are clipped to ``[0, 1]`` only for the harmonic combination; raw means are
    returned unchanged so improvements and pathological perturbations remain
    visible.
    """

    original = _as_numpy(original_probabilities, name="original_probabilities")
    explanation = _as_numpy(explanation_probabilities, name="explanation_probabilities")
    complement = _as_numpy(complement_probabilities, name="complement_probabilities")
    try:
        original, explanation, complement = np.broadcast_arrays(original, explanation, complement)
    except ValueError as error:
        raise ValueError("probability arrays must be broadcast-compatible") from error
    for name, values in (
        ("original_probabilities", original),
        ("explanation_probabilities", explanation),
        ("complement_probabilities", complement),
    ):
        if ((values < 0) | (values > 1)).any():
            raise ValueError(f"{name} must contain probabilities in [0, 1]")

    sufficiency = float(np.mean(original - explanation))
    comprehensiveness = float(np.mean(original - complement))
    sufficiency_quality = float(np.clip(1.0 - sufficiency, 0.0, 1.0))
    necessity_quality = float(np.clip(comprehensiveness, 0.0, 1.0))
    fidelity = _harmonic_mean(sufficiency_quality, necessity_quality)
    return {
        "sufficiency": sufficiency,
        "comprehensiveness": comprehensiveness,
        "fidelity": fidelity,
    }


def _harmonic_mean(first: float, second: float) -> float:
    return 0.0 if first + second == 0 else float(2.0 * first * second / (first + second))


def faithfulness_correlation(
    importances: ArrayLike | torch.Tensor,
    prediction_drops: ArrayLike | torch.Tensor,
    *,
    method: Correlation = "pearson",
) -> float:
    """Correlate attribution importance with measured prediction impact.

    ``prediction_drops[i]`` should be the decrease in the explained-label
    probability after perturbing element ``i``. Higher positive correlation is
    better. Constant inputs have undefined correlation and return ``nan``.
    """

    scores = _as_vector(importances, name="importances")
    drops = _as_vector(prediction_drops, name="prediction_drops")
    if scores.shape != drops.shape:
        raise ValueError("importances and prediction_drops must have the same shape")
    if method == "spearman":
        scores = _average_ranks(scores)
        drops = _average_ranks(drops)
    elif method != "pearson":
        raise ValueError("method must be 'pearson' or 'spearman'")
    if np.ptp(scores) == 0 or np.ptp(drops) == 0:
        return np.nan
    return float(np.corrcoef(scores, drops)[0, 1])


def _average_ranks(values: NDArray[np.float64]) -> NDArray[np.float64]:
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    ranks = np.empty(values.size, dtype=float)
    start = 0
    while start < values.size:
        stop = start + 1
        while stop < values.size and sorted_values[stop] == sorted_values[start]:
            stop += 1
        ranks[order[start:stop]] = (start + stop - 1) / 2.0
        start = stop
    return ranks


def infidelity(
    importances: ArrayLike | torch.Tensor,
    perturbation_masks: ArrayLike | torch.Tensor,
    prediction_drops: ArrayLike | torch.Tensor,
) -> float:
    """Return attribution infidelity under a caller-supplied perturbation set.

    Each row of ``perturbation_masks`` identifies jointly perturbed elements.
    The summed attribution for that row is compared with its measured prediction
    drop. Lower mean squared error is better.
    """

    scores = _as_vector(importances, name="importances")
    masks = _as_numpy(perturbation_masks, name="perturbation_masks")
    drops = _as_vector(prediction_drops, name="prediction_drops")
    if masks.ndim != 2 or masks.shape[1] != scores.size:
        raise ValueError("perturbation_masks must have shape [num_perturbations, num_importances]")
    if masks.shape[0] != drops.size:
        raise ValueError("one prediction drop is required per perturbation mask")
    attribution_drops = masks @ scores
    return float(np.mean(np.square(attribution_drops - drops)))


def explanation_stability(
    first: ArrayLike | torch.Tensor,
    second: ArrayLike | torch.Tensor,
    *,
    method: Literal["cosine", "spearman"] = "cosine",
) -> float:
    """Measure agreement between explanations for equivalent nearby inputs."""

    left = _as_vector(first, name="first")
    right = _as_vector(second, name="second")
    if left.shape != right.shape:
        raise ValueError("explanations must have the same shape")
    if method == "spearman":
        return faithfulness_correlation(left, right, method="spearman")
    if method != "cosine":
        raise ValueError("method must be 'cosine' or 'spearman'")
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    if denominator == 0:
        return np.nan
    return float(np.dot(left, right) / denominator)
