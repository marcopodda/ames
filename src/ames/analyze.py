"""Hydra entry point for reproducible dataset-wide analysis."""

import json
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import pandas as pd
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from ames import settings
from ames.analysis.dataset import (
    format_classification_report,
    format_explanation_report,
    run_model,
    summarize,
)
from ames.datamodule.dataset import MolDataset, preprocessing_key, train_overlap
from ames.modules.model import Model
from ames.utils import RankedLogger, configure_runtime, task_wrapper
from ames.utils.provenance import run_identity, sha256, write_json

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
    data_root = Path(cfg.paths.data_dir) / "ames"
    dataset = MolDataset(cfg.partition, root=data_root)

    predictions, cam_data, explanation_metrics, timing = run_model(
        model,
        dataset,
        batch_size=cfg.batch_size,
        device=cfg.device,
        distribute_bias=cfg.distribute_bias,
    )
    # Stereoisomers of training molecules have identical labels; flag them so
    # results can also be reported on molecules with no train counterpart.
    overlap = np.asarray(
        train_overlap(predictions["smiles"], root=data_root)
        if cfg.partition != "train"
        else np.zeros(len(predictions), dtype=bool)
    )
    predictions.insert(2, "train_stereo_overlap", overlap)
    explanation_metrics.insert(
        2,
        "train_stereo_overlap",
        overlap[explanation_metrics["molecule_index"].to_numpy()],
    )

    overview, table = summarize(predictions, explanation_metrics)
    overview.update(timing)
    reports = [
        format_classification_report(overview, table, partition=cfg.partition),
        format_explanation_report(overview, table, partition=cfg.partition),
    ]
    subsets = {}
    if overlap.any():
        subset_overview, subset_table = summarize(
            predictions, explanation_metrics, molecules=~overlap
        )
        label = "no train stereoisomer"
        subsets["no_train_stereo_overlap"] = (subset_overview, subset_table)
        overview["train_stereo_overlap_molecules"] = int(overlap.sum())
        reports += [
            format_classification_report(
                subset_overview, subset_table, partition=cfg.partition, subset=label
            ),
            format_explanation_report(
                subset_overview, subset_table, partition=cfg.partition, subset=label
            ),
        ]
    for report in reports:
        print(report, end="\n\n")

    output_dir = Path(HydraConfig.get().runtime.output_dir)
    provenance = build_provenance(cfg, checkpoint, dataset, model, overview)
    write_analysis_artifacts(
        output_dir,
        overview,
        table,
        predictions,
        cam_data,
        explanation_metrics,
        reports[0],
        reports[1],
        provenance,
        subsets=subsets,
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
    *,
    subsets=None,
):
    """Write human-readable reports and machine-readable analysis artifacts.

    ``subsets`` maps a name to an ``(overview, table)`` pair. Each subset gets
    ``per_class_<name>.csv``, reports appended to the text files, and an entry
    under ``subsets`` in ``overview.json``.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    subsets = subsets or {}
    (output_dir / "classification.txt").write_text(
        f"{classification_report}\n", encoding="utf-8"
    )
    (output_dir / "explanation.txt").write_text(
        f"{explanation_report}\n", encoding="utf-8"
    )
    table.to_csv(output_dir / "per_class.csv", index=False)
    partition = provenance["dataset"]["partition"]
    for name, (subset_overview, subset_table) in subsets.items():
        subset_table.to_csv(output_dir / f"per_class_{name}.csv", index=False)
        label = name.replace("_", " ")
        for filename, formatter in (
            ("classification.txt", format_classification_report),
            ("explanation.txt", format_explanation_report),
        ):
            report = formatter(subset_overview, subset_table, partition=partition, subset=label)
            with (output_dir / filename).open("a", encoding="utf-8") as handle:
                handle.write(f"\n{report}\n")
    if subsets:
        overview = {**overview, "subsets": {name: values[0] for name, values in subsets.items()}}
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
    write_json(output_dir / "overview.json", overview)
    write_json(output_dir / "provenance.json", provenance)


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
    data_dir = Path(cfg.paths.data_dir) / "ames"
    return {
        **run_identity(data_dir=data_dir),
        "checkpoint": {
            "path": checkpoint,
            "sha256": sha256(checkpoint),
            "size": checkpoint.stat().st_size,
        },
        "training": training_provenance(checkpoint),
        "dataset": {
            "partition": cfg.partition,
            "processed_path": processed_path,
            "sha256": sha256(processed_path),
            "cache_version": dataset.CACHE_VERSION,
            "preprocessing_key": preprocessing_key(),
            "molecules": len(dataset),
        },
        "evaluation": {
            "classification_threshold": 0.5,
            "batch_size": cfg.batch_size,
            "device": overview["device"],
            "distribute_bias": cfg.distribute_bias,
            "class_order": settings.SMARTS_NAMES,
        },
        "model_hyperparameters": dict(model.hparams),
    }


def training_provenance(checkpoint):
    """Read the training run's seed and identity next to its checkpoint, if present."""
    run_dir = checkpoint.parent.parent if checkpoint.parent.name == "checkpoints" else None
    if run_dir is None:
        return None
    saved = run_dir / "provenance.json"
    if saved.is_file():
        values = json.loads(saved.read_text(encoding="utf-8"))
        return {
            "run_dir": run_dir,
            "seed": values.get("seed"),
            "git": values.get("git"),
            "raw_data_sha256": values.get("raw_data_sha256"),
        }
    hydra_config = run_dir / ".hydra" / "config.yaml"
    if hydra_config.is_file():
        return {"run_dir": run_dir, "seed": OmegaConf.load(hydra_config).get("seed")}
    return {"run_dir": run_dir, "seed": None}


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
