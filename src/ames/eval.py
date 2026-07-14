from pathlib import Path
from typing import Any

import hydra
import pandas as pd
import torch
from hydra.core.hydra_config import HydraConfig
from lightning import LightningDataModule, LightningModule, Trainer
from lightning.pytorch.loggers import Logger
from omegaconf import DictConfig

from ames import settings
from ames.utils import (
    RankedLogger,
    configure_runtime,
    instantiate_loggers,
    log_hyperparameters,
    task_wrapper,
)

log = RankedLogger(__name__, rank_zero_only=True)
PREDICTION_STAGES = ("train", "val", "test")

torch.set_float32_matmul_precision("medium")


def save_prediction_batches(predictions, output_dir: Path) -> None:
    """Flatten Lightning's per-loader batches and save one CSV per split."""
    csv_dir = output_dir / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    columns = ["smiles", *settings.SMARTS_NAMES]
    for stage, batches in zip(PREDICTION_STAGES, predictions, strict=True):
        rows = [row for batch in batches for row in batch]
        pd.DataFrame(rows, columns=columns).to_csv(
            csv_dir / f"{stage}_predictions.csv", index=False
        )


@task_wrapper
def evaluate(cfg: DictConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluates given checkpoint on a datamodule testset.

    The task wrapper reports the output directory and lets failures propagate
    unchanged.

    :param cfg: DictConfig configuration composed by Hydra.
    :return: Tuple[dict, dict] with metrics and dict with all instantiated objects.
    """
    if not cfg.ckpt_path:
        raise ValueError("ckpt_path is required for evaluation")

    log.info(f"Instantiating datamodule <{cfg.datamodule._target_}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.datamodule)

    log.info(f"Instantiating model <{cfg.model._target_}>")
    model: LightningModule = hydra.utils.instantiate(cfg.model)

    log.info("Instantiating loggers...")
    logger: list[Logger] = instantiate_loggers(cfg.get("logger"))

    log.info(f"Instantiating trainer <{cfg.trainer._target_}>")
    trainer: Trainer = hydra.utils.instantiate(cfg.trainer, logger=logger)

    object_dict = {
        "cfg": cfg,
        "datamodule": datamodule,
        "model": model,
        "logger": logger,
        "trainer": trainer,
    }

    if logger:
        log.info("Logging hyperparameters!")
        log_hyperparameters(cfg, model, trainer)

    log.info("Starting testing!")
    trainer.test(model=model, datamodule=datamodule, ckpt_path=cfg.ckpt_path, weights_only=False)
    metric_dict = dict(trainer.callback_metrics)

    predictions = trainer.predict(
        model=model,
        datamodule=datamodule,
        ckpt_path=cfg.ckpt_path,
        weights_only=False,
    )
    save_prediction_batches(predictions, Path(HydraConfig.get().runtime.output_dir))

    return metric_dict, object_dict


@hydra.main(
    version_base="1.3",
    config_path=settings.CONFIG_DIR.as_posix(),
    config_name="eval.yaml",
)
def main(cfg: DictConfig) -> None:
    """Main entry point for evaluation.

    :param cfg: DictConfig configuration composed by Hydra.
    """
    configure_runtime(cfg)

    evaluate(cfg)


if __name__ == "__main__":
    main()
