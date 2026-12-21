import numpy as np
import pandas as pd

from ames import settings
from ames.analysis.dataset import (
    format_classification_report,
    format_explanation_report,
    summarize,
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
        "explanation_f1_class_macro": 0.4,
        "explanation_f1_pair_mean": 0.45,
        "explanation_roc_auc_class_macro": 0.9,
        "explanation_roc_auc_pair_mean": 0.91,
        "explanation_average_precision_class_macro": 0.8,
        "explanation_average_precision_pair_mean": 0.81,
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
        "average_precision": 0.8,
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
    assert "Core reference" not in report


def test_explanation_report_is_plain_tabulated_text_and_explains_denominator():
    overview, table = example_results()

    report = format_explanation_report(overview, table, partition="test")

    assert "CAM explanation plausibility" in report
    assert "Core reference" in report
    assert "50.0%" in report
    assert "╭" in report
    assert "positive labels with a non-empty provider-defined core mask" in report
    assert "<table" not in report
    assert "Adjusted" not in report
    assert "0.400 / 0.450" in report
    assert "class macro / pair mean" in report
    assert "top-k precision, recall, and F1 are the same value" in report


def test_reports_name_the_subset():
    overview, table = example_results()

    report = format_explanation_report(overview, table, partition="test", subset="no overlap")

    assert "test (no overlap)" in report


def make_rows():
    """Two molecules; class 0 has two positive pairs with different metrics."""
    predictions = {"molecule_index": [0, 1], "smiles": ["A", "B"]}
    for index, name in enumerate(settings.SMARTS_NAMES):
        positive = [1, 1] if index == 0 else [0, 0]
        predictions[f"target_{name}"] = positive
        predictions[f"logit_{name}"] = [1.0, -1.0] if index == 0 else [-1.0, -1.0]
        predictions[f"probability_{name}"] = [0.7, 0.3] if index == 0 else [0.3, 0.3]
        predictions[f"prediction_{name}"] = [1, 0] if index == 0 else [0, 0]
    rows = []
    for molecule, f1 in ((0, 1.0), (1, 0.0)):
        for index, name in enumerate(settings.SMARTS_NAMES):
            eligible = index == 0
            rows.append({
                "molecule_index": molecule,
                "class": name,
                "target": int(eligible),
                "smarts_match": eligible,
                "roc_auc": 0.5 + f1 / 2 if eligible else np.nan,
                "average_precision": f1 if eligible else np.nan,
                "accuracy": f1 if eligible else np.nan,
                "f1": f1 if eligible else np.nan,
                "precision": f1 if eligible else np.nan,
                "recall": f1 if eligible else np.nan,
                "jaccard": f1 if eligible else np.nan,
                "sparsity": 0.5 if eligible else np.nan,
            })
    return pd.DataFrame(predictions), pd.DataFrame(rows)


def test_summarize_reports_all_molecules_and_subsets():
    predictions, rows = make_rows()

    overview, table = summarize(predictions, rows)
    subset_overview, subset_table = summarize(predictions, rows, molecules=[True, False])

    assert overview["molecules"] == 2
    assert table.loc[0, "f1"] == 0.5
    assert table.loc[0, "classification_recall"] == 0.5
    assert overview["explanation_f1_pair_mean"] == 0.5
    assert overview["explanation_f1_class_macro"] == 0.5
    assert overview["mask_coverage"] == 1.0
    assert subset_overview["molecules"] == 1
    assert subset_table.loc[0, "f1"] == 1.0
    assert subset_table.loc[0, "classification_recall"] == 1.0
