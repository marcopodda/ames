from pathlib import Path
from typing import Any

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from lightning import LightningDataModule, Trainer
from lightning.pytorch.loggers import Logger
from omegaconf import DictConfig

from ames import settings
from ames.modules.model import Model
from ames.utils import (
    RankedLogger,
    configure_runtime,
    instantiate_loggers,
    log_hyperparameters,
    task_wrapper,
)
from ames.utils.provenance import run_identity, sha256, write_json

log = RankedLogger(__name__, rank_zero_only=True)
torch.set_float32_matmul_precision("medium")


@task_wrapper
def evaluate(cfg: DictConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate a checkpoint on the test split.

    The architecture comes from the checkpoint's saved hyperparameters, never
    from the model config: options such as ``self_contribution`` add no
    parameters, so loading weights into a configured model can silently
    evaluate a different network.

    :param cfg: DictConfig configuration composed by Hydra.
    :return: Tuple[dict, dict] with metrics and dict with all instantiated objects.
    """
    if not cfg.ckpt_path:
        raise ValueError("ckpt_path is required for evaluation")
    checkpoint = Path(cfg.ckpt_path).expanduser().resolve()

    log.info(f"Instantiating datamodule <{cfg.datamodule._target_}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.datamodule)

    log.info(f"Loading model from checkpoint <{checkpoint}>")
    model = Model.load_from_checkpoint(checkpoint, weights_only=False)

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
    trainer.test(model=model, datamodule=datamodule)
    metric_dict = dict(trainer.callback_metrics)

    provenance = run_identity(cfg, data_dir=cfg.datamodule.data_dir)
    provenance["checkpoint"] = {"path": checkpoint, "sha256": sha256(checkpoint)}
    provenance["model_hyperparameters"] = dict(model.hparams)
    provenance["metrics"] = {name: float(value) for name, value in metric_dict.items()}
    write_json(Path(HydraConfig.get().runtime.output_dir) / "provenance.json", provenance)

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
