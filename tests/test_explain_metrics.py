import numpy as np
import pytest

from ames.explain.metrics import (
    explanation_sparsity,
    explanation_stability,
    faithfulness_correlation,
    fidelity_metrics,
    infidelity,
    plausibility_metrics,
    top_k_mask,
)


def test_top_k_mask_selects_exactly_k_values_when_scores_tie():
    mask = top_k_mask([0.8, 0.8, 0.1], k=1)

    np.testing.assert_array_equal(mask, [1, 0, 0])


def test_plausibility_reports_ranking_and_hard_mask_metrics():
    metrics = plausibility_metrics(
        ground_truth=[1, 0, 1, 0],
        importances=[0.9, 0.2, 0.8, 0.1],
    )

    assert metrics == {
        "roc_auc": 1.0,
        "average_precision": 1.0,
        "accuracy": 1.0,
        "f1": 1.0,
        "precision": 1.0,
        "recall": 1.0,
        "jaccard": 1.0,
        "sparsity": 0.5,
    }


def test_plausibility_selects_or_macro_averages_multilabel_masks():
    ground_truth = np.array([[1, 0], [0, 1], [0, 0]])
    importances = np.array([[0.9, 0.1], [0.2, 0.8], [0.1, 0.2]])

    aggregate = plausibility_metrics(ground_truth, importances)
    selected = plausibility_metrics(ground_truth, importances, target=1)

    assert aggregate["roc_auc"] == 1.0
    assert selected["average_precision"] == 1.0


def test_plausibility_leaves_undefined_roc_auc_visible():
    metrics = plausibility_metrics([0, 0, 0], [0.3, 0.2, 0.1])

    assert all(np.isnan(value) for value in metrics.values())


def test_plausibility_macro_average_excludes_absent_labels():
    ground_truth = np.array([[1, 0], [0, 0], [0, 0]])
    importances = np.array([[0.9, 0.3], [0.2, 0.2], [0.1, 0.1]])

    metrics = plausibility_metrics(ground_truth, importances)

    assert metrics == {
        "roc_auc": 1.0,
        "average_precision": 1.0,
        "accuracy": 1.0,
        "f1": 1.0,
        "precision": 1.0,
        "recall": 1.0,
        "jaccard": 1.0,
        "sparsity": pytest.approx(2 / 3),
    }


def test_fidelity_balances_sufficiency_and_comprehensiveness():
    metrics = fidelity_metrics(
        original_probabilities=0.8,
        explanation_probabilities=[0.75, 0.75],
        complement_probabilities=[0.1, 0.1],
    )

    assert metrics["sufficiency"] == pytest.approx(0.05)
    assert metrics["comprehensiveness"] == pytest.approx(0.7)
    assert metrics["fidelity"] == pytest.approx(2 * 0.95 * 0.7 / (0.95 + 0.7))


def test_faithfulness_and_infidelity_match_known_perturbation_effects():
    importances = np.array([0.1, 0.4, 0.2])
    singleton_perturbations = np.eye(3)

    assert faithfulness_correlation(importances, importances) == pytest.approx(1.0)
    assert faithfulness_correlation(importances, importances, method="spearman") == pytest.approx(1.0)
    assert infidelity(importances, singleton_perturbations, importances) == 0.0


def test_sparsity_and_stability_have_explicit_edge_case_semantics():
    assert explanation_sparsity([1, 0, 0, 0]) == 0.75
    assert explanation_stability([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)
    assert np.isnan(explanation_stability([0, 0], [1, 0]))
