from types import SimpleNamespace

import numpy as np
import pandas as pd

from ames import settings
from ames.analysis.diagnostics import (
    calibration_diagnostics,
    cam_diagnostics,
    classification_explanation_diagnostics,
    compare_analysis_runs,
    error_diagnostics,
    smarts_audit_candidates,
    threshold_diagnostics,
)


def example_run():
    rows = {"molecule_index": [0, 1], "smiles": ["CF", "CC"]}
    for index, name in enumerate(settings.SMARTS_NAMES):
        target = np.array([1, 0]) if index == 0 else np.zeros(2, dtype=int)
        probability = np.array([0.4, 0.2]) if index == 0 else np.array([0.1, 0.1])
        rows[f"target_{name}"] = target
        rows[f"probability_{name}"] = probability
        rows[f"prediction_{name}"] = (probability >= 0.5).astype(int)
        rows[f"logit_{name}"] = np.log(probability / (1 - probability))
    predictions = pd.DataFrame(rows)

    explanation_rows = []
    for molecule_index, smiles in enumerate(("CF", "CC")):
        for class_index, name in enumerate(settings.SMARTS_NAMES):
            target = int(class_index == 0 and molecule_index == 0)
            explanation_rows.append({
                "molecule_index": molecule_index,
                "smiles": smiles,
                "class": name,
                "target": target,
                "prediction": 0,
                "probability": predictions.loc[molecule_index, f"probability_{name}"],
                "num_atoms": 2,
                "reference_atoms": target,
                "smarts_match": bool(target),
                "roc_auc": 1.0 if target else np.nan,
                "f1": 1.0 if target else np.nan,
                "jaccard": 1.0 if target else np.nan,
            })

    values = np.zeros((4, len(settings.SMARTS_NAMES)), dtype=np.float32)
    bias = np.array([
        predictions.loc[0, f"logit_{name}"] for name in settings.SMARTS_NAMES
    ], dtype=np.float32)
    errors = pd.DataFrame([{
        "molecule_index": 0,
        "smiles": "CF",
        "class": "halide",
        "error": "false_negative",
        "target": 1,
        "prediction": 0,
        "logit": predictions.loc[0, "logit_halide"],
        "probability": 0.4,
        "threshold_margin": 0.1,
    }])
    return SimpleNamespace(
        predictions=predictions,
        explanation_metrics=pd.DataFrame(explanation_rows),
        errors=errors,
        cam={
            "values": values,
            "masks": np.zeros_like(values, dtype=bool),
            "offsets": np.array([0, 2, 4]),
            "bias": bias,
            "distribute_bias": np.array(False),
        },
    )


def test_classification_diagnostics_preserve_per_class_contracts():
    run = example_run()

    calibration, summary = calibration_diagnostics(run, bins=5)
    thresholds = threshold_diagnostics(run, thresholds=[0.4, 0.5])
    errors, error_summary = error_diagnostics(run)

    assert set(summary["class"]) == set(settings.SMARTS_NAMES)
    assert len(calibration) >= len(settings.SMARTS_NAMES)
    assert len(thresholds) == 2 * len(settings.SMARTS_NAMES)
    assert errors.iloc[0]["predicted_confidence"] == 0.6
    assert error_summary.iloc[0]["count"] == 1


def test_explanation_and_cam_diagnostics_use_saved_rows_and_conserve_logits():
    run = example_run()

    eligible, summary = classification_explanation_diagnostics(run)
    audit = smarts_audit_candidates(run)
    cam = cam_diagnostics(run)

    assert len(eligible) == 1
    assert summary.iloc[0]["mean_f1"] == 1.0
    assert audit.empty
    assert cam["reconstruction_error"].max() < 1e-6


def test_comparing_a_run_with_itself_is_stable():
    run = example_run()

    details, summary = compare_analysis_runs(run, run)

    assert not details["prediction_changed"].any()
    assert (summary["mean_absolute_probability_change"] == 0).all()
