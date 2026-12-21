import json

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from ames import settings
from ames.analysis.artifacts import is_current, load_analysis_run
from ames.analyze import write_analysis_artifacts
from ames.datamodule.dataset import MolDataset, preprocessing_key


def test_analysis_artifacts_are_human_and_machine_readable(tmp_path):
    overview = {"molecules": 2, "roc_auc": np.nan}
    table = pd.DataFrame([{"class": "Halide", "f1": 0.75}])
    predictions = pd.DataFrame([{
        "molecule_index": 0,
        "smiles": "CF",
        "target_halide": 1,
        "logit_halide": -2.0,
        "probability_halide": 0.12,
        "prediction_halide": 0,
    }])
    for name in settings.SMARTS_NAMES[1:]:
        predictions[f"target_{name}"] = 0
        predictions[f"logit_{name}"] = -2.0
        predictions[f"probability_{name}"] = 0.12
        predictions[f"prediction_{name}"] = 0
    explanation_metrics = pd.DataFrame([{
        "molecule_index": 0,
        "smiles": "CF",
        "class": "halide",
        "target": 1,
        "prediction": 0,
        "probability": 0.12,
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
    provenance = {
        "checkpoint": {"path": tmp_path / "model.ckpt"},
        "dataset": {"partition": "test", "cache_version": MolDataset.CACHE_VERSION},
        "model": OmegaConf.create({"layers": 2}),
    }

    write_analysis_artifacts(
        tmp_path,
        overview,
        table,
        predictions,
        cam_data,
        explanation_metrics,
        "classification report",
        "explanation report",
        provenance,
    )

    assert (tmp_path / "classification.txt").read_text() == "classification report\n"
    assert (tmp_path / "explanation.txt").read_text() == "explanation report\n"
    assert pd.read_csv(tmp_path / "per_class.csv").to_dict("records") == [
        {"class": "Halide", "f1": 0.75}
    ]
    assert pd.read_csv(tmp_path / "test_predictions.csv").to_dict("records") == [
        {"molecule_index": 0, "smiles": "CF", **dict.fromkeys(settings.SMARTS_NAMES, 0)}
    ]
    pd.testing.assert_frame_equal(
        pd.read_parquet(tmp_path / "predictions.parquet"), predictions
    )
    pd.testing.assert_frame_equal(
        pd.read_csv(tmp_path / "explanation_metrics.csv"),
        explanation_metrics,
        check_dtype=False,
    )
    errors = pd.read_csv(tmp_path / "errors.csv")
    assert errors[["molecule_index", "class", "error"]].to_dict("records") == [
        {"molecule_index": 0, "class": "halide", "error": "false_negative"}
    ]
    with np.load(tmp_path / "cam_values.npz", allow_pickle=False) as archive:
        for name, values in cam_data.items():
            np.testing.assert_array_equal(archive[name], values)
    assert json.loads((tmp_path / "overview.json").read_text()) == {
        "molecules": 2,
        "roc_auc": None,
    }
    assert json.loads((tmp_path / "provenance.json").read_text())["checkpoint"][
        "path"
    ].endswith("model.ckpt")
    assert json.loads((tmp_path / "provenance.json").read_text())["model"] == {
        "layers": 2
    }

    run = load_analysis_run(tmp_path)
    results, ground_truth, metrics = run.molecule(0)
    assert results["smiles"] == "CF"
    assert results["true"][0] == 1
    assert results["pred"][0] == 0
    assert ground_truth.shape == (2, 1)
    assert metrics["f1"] == 1.0


def test_stale_analysis_runs_are_rejected_unless_allowed(tmp_path):
    provenance = tmp_path / "provenance.json"
    provenance.write_text(json.dumps({"dataset": {"cache_version": MolDataset.CACHE_VERSION - 1}}))
    assert not is_current(tmp_path)

    provenance.write_text(json.dumps({"dataset": {"preprocessing_key": "different"}}))
    assert not is_current(tmp_path)

    provenance.write_text(json.dumps({"dataset": {"preprocessing_key": preprocessing_key()}}))
    assert is_current(tmp_path)
