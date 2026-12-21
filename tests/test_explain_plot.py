import torch
from rdkit import Chem

from ames.analysis import visualization
from ames.analysis.visualization import (
    export_explanation,
    highlight_atoms,
    render_explanation,
)


def test_highlight_atoms_draws_multiclass_outline_rings():
    mol = Chem.MolFromSmiles("CCO")
    importances = torch.zeros((3, 10))
    importances[0, 0] = 1.0
    importances[0, 1] = 0.5

    svg = highlight_atoms(mol, importances)

    assert "fill:none" in svg
    assert "#1F77B4" in svg
    assert "#FF7F0E" in svg


def test_highlight_atoms_draws_binary_reference_without_opacity_encoding():
    mol = Chem.MolFromSmiles("CCO")
    reference = torch.zeros((3, 10))
    reference[0, 1] = 1

    svg = highlight_atoms(mol, reference, encode_magnitude=False)

    assert "#FF7F0E" in svg


def test_render_explanation_builds_self_contained_scientific_dashboard():
    importances = torch.zeros((3, 10))
    results = {
        "smiles": "CCO",
        "index": 7,
        "true": [0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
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
        "sparsity": 0.9,
    }
    ground_truth = torch.zeros((3, 10))
    ground_truth[2, 9] = 1

    dashboard = render_explanation(results, metrics, ground_truth)

    assert dashboard.count("ames-card") >= 3
    assert "INDEX&nbsp;&nbsp;7" in dashboard
    assert "Ground truth" not in dashboard
    assert "Model prediction" not in dashboard
    assert dashboard.count('<div class="ames-chip-list">') == 2
    assert "ames-labels" not in dashboard
    assert "ames-panel-labels" in dashboard
    assert "target=" not in dashboard
    assert "Opacity represents magnitude" in dashboard
    assert "hydroxyl" in dashboard
    assert "ROC AUC" in dashboard
    assert "1.000" in dashboard
    assert "aspect-ratio:8/9" in dashboard
    assert "ames-side" in dashboard
    assert "grid-template-columns:1fr 1fr" in dashboard
    assert "Model evidence" in dashboard
    assert "RDKit SMARTS reference" in dashboard
    assert "Binary atom membership" in dashboard
    assert "Opacity encodes positive CAM magnitude" in dashboard
    assert "@media print" in dashboard


def test_render_explanation_identifies_empty_rdkit_reference():
    results = {
        "smiles": "CCO",
        "true": [0] * 10,
        "pred": [0] * 10,
        "imp": torch.zeros((3, 10)),
    }

    dashboard = render_explanation(results, ground_truth=torch.zeros((3, 10)))

    assert "No RDKit SMARTS atom match" in dashboard


def test_export_explanation_writes_renderer_output(tmp_path, monkeypatch):
    monkeypatch.setattr(
        visualization,
        "render_explanation",
        lambda results, metrics, ground_truth: "dashboard",
    )
    captured = {}

    def fake_png(dashboard, **kwargs):
        captured.update(kwargs)
        return b"png"

    monkeypatch.setattr(visualization, "html_to_png", fake_png)
    output_path = tmp_path / "explanation.png"

    result = export_explanation({}, {}, output_path)

    assert result == output_path
    assert output_path.read_bytes() == b"png"
    assert captured == {"window_size": (800, 900), "crop": False, "scale": 3}


def test_export_explanation_supports_svg(tmp_path, monkeypatch):
    monkeypatch.setattr(
        visualization,
        "render_explanation",
        lambda results, metrics, ground_truth: "dashboard",
    )
    monkeypatch.setattr(visualization, "html_to_svg", lambda dashboard, **kwargs: b"<svg/>")
    output_path = tmp_path / "explanation.svg"

    export_explanation({}, {}, output_path)

    assert output_path.read_bytes() == b"<svg/>"
