"""Hydra entry point for reproducible dataset-wide analysis."""

import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import pandas as pd
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from ames import settings
from ames.analysis.dataset import (
    evaluate_dataset,
    format_classification_report,
    format_explanation_report,
)
from ames.datamodule.dataset import MolDataset
from ames.modules.model import Model
from ames.utils import RankedLogger, configure_runtime, task_wrapper

log = RankedLogger(__name__, rank_zero_only=True)


@task_wrapper
def analyze(cfg: DictConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate one explicit checkpoint and write reproducible report artifacts."""
    checkpoint = Path(cfg.ckpt_path).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    if cfg.partition not in MolDataset.PARTITIONS:
        raise ValueError(f"partition must be one of {sorted(MolDataset.PARTITIONS)}")

    log.info(f"Loading checkpoint: {checkpoint}")
    model = Model.load_from_checkpoint(checkpoint, weights_only=False)
    model.analysis_checkpoint_path = checkpoint
    dataset = MolDataset(cfg.partition, root=Path(cfg.paths.data_dir) / "ames")
    cache_path = Path(cfg.cache_path) if cfg.use_cache else None

    overview, table, predictions, cam_data, explanation_metrics = evaluate_dataset(
        model,
        dataset,
        batch_size=cfg.batch_size,
        device=cfg.device,
        distribute_bias=cfg.distribute_bias,
        cache_path=cache_path,
        return_artifacts=True,
    )
    classification = format_classification_report(
        overview, table, partition=cfg.partition
    )
    explanation = format_explanation_report(overview, table, partition=cfg.partition)
    print(classification)
    print()
    print(explanation)

    output_dir = Path(HydraConfig.get().runtime.output_dir)
    provenance = build_provenance(cfg, checkpoint, dataset, model, overview)
    write_analysis_artifacts(
        output_dir,
        overview,
        table,
        predictions,
        cam_data,
        explanation_metrics,
        classification,
        explanation,
        provenance,
    )
    return overview, {
        "cfg": cfg,
        "model": model,
        "dataset": dataset,
        "table": table,
        "provenance": provenance,
    }


def write_analysis_artifacts(
    output_dir,
    overview,
    table,
    predictions,
    cam_data,
    explanation_metrics,
    classification_report,
    explanation_report,
    provenance,
):
    """Write human-readable reports and machine-readable analysis artifacts."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "classification.txt").write_text(
        f"{classification_report}\n", encoding="utf-8"
    )
    (output_dir / "explanation.txt").write_text(
        f"{explanation_report}\n", encoding="utf-8"
    )
    table.to_csv(output_dir / "per_class.csv", index=False)
    partition = provenance["dataset"]["partition"]
    prediction_columns = [f"prediction_{name}" for name in settings.SMARTS_NAMES]
    binary_predictions = predictions[["molecule_index", "smiles", *prediction_columns]]
    binary_predictions = binary_predictions.rename(
        columns={f"prediction_{name}": name for name in settings.SMARTS_NAMES}
    )
    binary_predictions.to_csv(
        output_dir / f"{partition}_predictions.csv", index=False
    )
    predictions.to_parquet(output_dir / "predictions.parquet", index=False)
    explanation_metrics.to_csv(output_dir / "explanation_metrics.csv", index=False)
    classification_errors(predictions).to_csv(output_dir / "errors.csv", index=False)
    np.savez_compressed(output_dir / "cam_values.npz", **cam_data)
    _write_json(output_dir / "overview.json", overview)
    _write_json(output_dir / "provenance.json", provenance)


def classification_errors(predictions):
    """Return one row per false-positive or false-negative molecule/class pair."""
    rows = []
    for name in settings.SMARTS_NAMES:
        target = predictions[f"target_{name}"]
        prediction = predictions[f"prediction_{name}"]
        probability = predictions[f"probability_{name}"]
        errors = target != prediction
        if not errors.any():
            continue
        rows.append(pd.DataFrame({
            "molecule_index": predictions.loc[errors, "molecule_index"].to_numpy(),
            "smiles": predictions.loc[errors, "smiles"].to_numpy(),
            "class": name,
            "error": np.where(target[errors] == 1, "false_negative", "false_positive"),
            "target": target[errors].to_numpy(),
            "prediction": prediction[errors].to_numpy(),
            "logit": predictions.loc[errors, f"logit_{name}"].to_numpy(),
            "probability": probability[errors].to_numpy(),
            "threshold_margin": (probability[errors] - 0.5).abs().to_numpy(),
        }))
    columns = (
        "molecule_index",
        "smiles",
        "class",
        "error",
        "target",
        "prediction",
        "logit",
        "probability",
        "threshold_margin",
    )
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=columns)


def build_provenance(cfg, checkpoint, dataset, model, overview):
    """Describe the exact checkpoint, data artifact, code environment, and policy."""
    processed_path = Path(dataset.processed_paths[0]).resolve()
    return {
        "checkpoint": {
            "path": checkpoint,
            "sha256": _sha256(checkpoint),
            "size": checkpoint.stat().st_size,
        },
        "dataset": {
            "partition": cfg.partition,
            "processed_path": processed_path,
            "sha256": _sha256(processed_path),
            "cache_version": dataset.CACHE_VERSION,
            "molecules": len(dataset),
        },
        "evaluation": {
            "classification_threshold": 0.5,
            "batch_size": cfg.batch_size,
            "device": overview["device"],
            "distribute_bias": cfg.distribute_bias,
            "cache_hit": overview["cache_hit"],
            "class_order": settings.SMARTS_NAMES,
        },
        "model_hyperparameters": dict(model.hparams),
        "software": {
            "ames": version("ames"),
            "python": platform.python_version(),
            "torch": torch.__version__,
        },
    }


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path, values):
    Path(path).write_text(
        json.dumps(_json_ready(values), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _json_ready(value):
    if OmegaConf.is_config(value):
        return _json_ready(OmegaConf.to_container(value, resolve=True))
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, torch.Tensor):
        return _json_ready(value.detach().cpu().tolist())
    if isinstance(value, np.generic):
        return _json_ready(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


@hydra.main(
    version_base="1.3",
    config_path=settings.CONFIG_DIR.as_posix(),
    config_name="analyze.yaml",
)
def main(cfg: DictConfig) -> None:
    """Run reproducible dataset analysis from the command line."""
    configure_runtime(cfg)
    analyze(cfg)


if __name__ == "__main__":
    main()
