import numpy as np
import pandas as pd

from ames.analysis.dataset import (
    _load_cached_results,
    _save_cached_results,
    format_classification_report,
    format_explanation_report,
)


def example_results():
    overview = {
        "molecules": 2,
        "positive_labels": 2,
        "smarts_matches": 1,
        "mask_coverage": 0.5,
        "classification_accuracy": 0.75,
        "classification_f1": 0.8,
        "classification_precision": 1.0,
        "classification_recall": 2 / 3,
        "explanation_f1": 0.4,
        "explanation_roc_auc": 0.9,
    }
    row = {
        "class": "Halide",
        "positives": 2,
        "smarts_matches": 1,
        "mask_coverage": 0.5,
        "classification_f1": 0.8,
        "classification_precision": 1.0,
        "classification_recall": 2 / 3,
        "classification_accuracy": 0.75,
        "roc_auc": 0.9,
        "f1": 0.4,
        "precision": 0.5,
        "recall": 1 / 3,
        "jaccard": 0.25,
    }
    return overview, pd.DataFrame([row])


def test_classification_report_is_plain_tabulated_text():
    overview, table = example_results()

    report = format_classification_report(overview, table, partition="test")

    assert "Classification performance" in report
    assert "F1 (macro)" in report
    assert "Precision (macro)" in report
    assert "inclusive sigmoid probability threshold of 0.5" in report
    assert "╭" in report
    assert "Functional group" in report
    assert "<table" not in report
    assert "SMARTS match" not in report


def test_explanation_report_is_plain_tabulated_text_and_explains_denominator():
    overview, table = example_results()

    report = format_explanation_report(overview, table, partition="test")

    assert "CAM explanation plausibility" in report
    assert "SMARTS match" in report
    assert "50.0%" in report
    assert "╭" in report
    assert "positive labels with a non-empty SMARTS mask" in report
    assert "<table" not in report
    assert "Adjusted" not in report


def test_dataset_result_cache_round_trips_and_rejects_a_different_key(tmp_path):
    overview, table = example_results()
    predictions = pd.DataFrame([{
        "molecule_index": 0,
        "smiles": "CF",
        "target_halide": 1,
        "logit_halide": 2.0,
        "probability_halide": 0.88,
        "prediction_halide": 1,
    }])
    explanation_details = pd.DataFrame([{
        "molecule_index": 0,
        "smiles": "CF",
        "class": "halide",
        "target": 1,
        "prediction": 1,
        "probability": 0.88,
        "num_atoms": 2,
        "reference_atoms": 1,
        "smarts_match": True,
        "roc_auc": 1.0,
        "f1": 1.0,
        "precision": 1.0,
        "recall": 1.0,
        "jaccard": 1.0,
    }])
    cam_data = {
        "values": np.ones((2, 1), dtype=np.float32),
        "masks": np.array([[True], [False]]),
        "offsets": np.array([0, 2]),
        "smiles": np.array(["CF"]),
        "class_names": np.array(["halide"]),
        "bias": np.array([0.1], dtype=np.float32),
        "distribute_bias": np.array(False),
    }
    path = tmp_path / "evaluation.json"

    _save_cached_results(
        path, "current", overview, table, predictions, cam_data, explanation_details
    )

    cached = _load_cached_results(path, "current")
    cached_overview, cached_table, cached_predictions, cached_cam, cached_details = cached
    assert cached_overview == overview
    pd.testing.assert_frame_equal(cached_table, table, check_dtype=False)
    pd.testing.assert_frame_equal(cached_predictions, predictions, check_dtype=False)
    pd.testing.assert_frame_equal(cached_details, explanation_details, check_dtype=False)
    for name, values in cam_data.items():
        np.testing.assert_array_equal(cached_cam[name], values)
    assert _load_cached_results(path, "stale") is None
