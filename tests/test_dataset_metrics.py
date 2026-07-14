import pandas as pd

from notebooks import dataset_analysis
from notebooks.dataset_analysis import export_dataset_metrics, render_dataset_metrics


def test_dataset_dashboard_explains_localization_denominator():
    overview = {
        "molecules": 2,
        "mask_coverage": 0.5,
        "classification_f1": 0.8,
        "localization_f1": 0.4,
        "localization_roc_auc": 0.9,
    }
    row = {
        "class": "Halide",
        "positives": 2,
        "localized": 1,
        "mask_coverage": 0.5,
        "classification_f1": 0.8,
        "classification_precision": 1.0,
        "classification_recall": 2 / 3,
        "classification_accuracy": 0.75,
        "roc_auc": 0.9,
        "average_precision": 0.8,
        "f1": 0.4,
        "jaccard": 0.25,
    }

    html = render_dataset_metrics(overview, pd.DataFrame([row]), partition="test")

    assert "Classification &amp; explanation plausibility" in html
    assert '<span>Classification</span>Precision' in html
    assert '<span>Classification</span>Accuracy' in html
    assert '<span>Explanation</span>ROC AUC' in html
    assert "ROC AUC" in html
    assert "Avg precision" not in html
    assert "50.0%" in html
    assert "non-empty SMARTS reference mask" in html
    assert "<th>Count</th>" in html
    assert "<th>SMARTS match</th>" in html
    assert "ground-truth positive examples" in html
    assert "Brief interpretation" not in html
    assert "macro-averaged across classes" in html
    assert "table classification metrics are per class" in html
    assert "sigmoid probability threshold of ≥ 0.5" in html


def test_dataset_dashboard_exports_as_16_by_9_png(monkeypatch, tmp_path):
    monkeypatch.setattr(dataset_analysis, "html_to_png", lambda *args, **kwargs: b"png")
    monkeypatch.setattr(dataset_analysis, "render_dataset_metrics", lambda *args, **kwargs: "html")
    output = tmp_path / "metrics.png"

    result = export_dataset_metrics(
        {
            "molecules": 0,
            "mask_coverage": 0.0,
            "classification_f1": 0.0,
            "localization_f1": 0.0,
            "localization_roc_auc": 0.0,
        },
        pd.DataFrame(),
        output,
    )

    assert result == output
    assert output.read_bytes() == b"png"


def test_dataset_dashboard_exports_svg(monkeypatch, tmp_path):
    monkeypatch.setattr(dataset_analysis, "html_to_svg", lambda *args, **kwargs: b"<svg/>")
    monkeypatch.setattr(dataset_analysis, "render_dataset_metrics", lambda *args, **kwargs: "html")
    output = tmp_path / "metrics.svg"

    result = export_dataset_metrics({}, pd.DataFrame(), output)

    assert result == output
    assert output.read_bytes() == b"<svg/>"
