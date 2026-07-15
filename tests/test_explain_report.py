import torch

from ames.analysis.report import build_explanation_report, save_explanation_report


def test_report_records_metrics_atoms_and_label_mask_inconsistencies(tmp_path):
    ground_truth = torch.zeros((3, 10), dtype=torch.int)
    ground_truth[2, 9] = 1
    importances = torch.zeros((3, 10))
    importances[2, 9] = 1
    results = {
        "smiles": "CCO",
        "index": 25,
        "true": [0, 1, 0, 0, 0, 0, 0, 0, 0, 1],
        "pred": [0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        "imp": importances,
    }
    metrics = {
        "roc_auc": 1.0,
        "average_precision": 1.0,
        "accuracy": 1.0,
        "f1": 1.0,
        "precision": 1.0,
        "recall": 1.0,
        "jaccard": 1.0,
        "sparsity": 2 / 3,
    }

    report = build_explanation_report(results, ground_truth, metrics, image_path="25.png")

    assert report.startswith("# CAM explanation report — Molecule 25")
    assert "![CAM explanation dashboard](25.png)" in report
    assert "| hydroxyl | O2 | O2 | 1.000 | 1.000 | 1.000 | 1.000 |" in report
    assert "**Amine: label–mask inconsistency.**" in report
    assert "Probable cause: the SMARTS does not cover this valid labeled form" in report
    assert "annotation-query failure, not evidence that the class label or model prediction is wrong" in report
    assert "not final chemical adjudications" in report

    output_path = tmp_path / "25.md"
    assert save_explanation_report(results, ground_truth, metrics, output_path) == output_path
    assert output_path.read_text().startswith("# CAM explanation report")
