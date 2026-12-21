from pathlib import Path
from typing import Any

import hydra
import lightning as L
import torch
from lightning import Callback, LightningDataModule, LightningModule, Trainer
from lightning.pytorch.loggers import Logger
from omegaconf import DictConfig, OmegaConf

from ames import settings
from ames.modules.model import require_matching_architecture
from ames.utils import (
    RankedLogger,
    configure_runtime,
    get_metric_value,
    instantiate_callbacks,
    instantiate_loggers,
    log_hyperparameters,
    task_wrapper,
)
from ames.utils.provenance import run_identity, write_json

log = RankedLogger(__name__, rank_zero_only=True)

torch.set_float32_matmul_precision("medium")


@task_wrapper
def train(cfg: DictConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    """Trains the model. Can additionally evaluate on a testset, using best weights obtained during
    training.

    The task wrapper reports the output directory and lets failures propagate to
    Hydra/Optuna unchanged.

    :param cfg: A DictConfig configuration composed by Hydra.
    :return: A tuple with metrics and dict with all instantiated objects.
    """
    if cfg.get("ckpt_path"):
        # Resuming with a different config would continue a different network.
        mp_params = OmegaConf.to_container(cfg.model.mp_params, resolve=True)
        require_matching_architecture(mp_params, cfg.ckpt_path)

    output_dir = Path(cfg.paths.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "provenance.json", run_identity(cfg, data_dir=cfg.datamodule.data_dir))

    # set seed for random number generators in pytorch, numpy and python.random
    if cfg.get("seed") is not None:
        L.seed_everything(cfg.seed, workers=True)

    log.info(f"Instantiating datamodule <{cfg.datamodule._target_}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.datamodule)

    log.info(f"Instantiating model <{cfg.model._target_}>")
    model: LightningModule = hydra.utils.instantiate(cfg.model)

    log.info("Instantiating callbacks...")
    callbacks: list[Callback] = instantiate_callbacks(cfg.get("callbacks"))

    log.info("Instantiating loggers...")
    logger: list[Logger] = instantiate_loggers(cfg.get("logger"))

    log.info(f"Instantiating trainer <{cfg.trainer._target_}>")
    trainer: Trainer = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=logger)

    object_dict = {
        "cfg": cfg,
        "datamodule": datamodule,
        "model": model,
        "callbacks": callbacks,
        "logger": logger,
        "trainer": trainer,
    }

    if logger:
        log.info("Logging hyperparameters!")
        log_hyperparameters(cfg, model, trainer)

    if cfg.get("train"):
        log.info("Starting training!")
        trainer.fit(model=model, datamodule=datamodule, ckpt_path=cfg.get("ckpt_path"))

    train_metrics = dict(trainer.callback_metrics)

    if cfg.get("test"):
        log.info("Starting testing!")
        ckpt_path = trainer.checkpoint_callback.best_model_path
        if ckpt_path == "":
            log.warning("Best ckpt not found! Using current weights for testing...")
            ckpt_path = None
        trainer.test(model=model, datamodule=datamodule, ckpt_path=ckpt_path, weights_only=False)
        log.info(f"Best ckpt path: {ckpt_path}")

    test_metrics = dict(trainer.callback_metrics)

    # merge train and test metrics
    metric_dict = {**train_metrics, **test_metrics}

    # Report the selected checkpoint's score, not the last epoch's value, for
    # the monitored metric. Optuna then ranks trials by the model they keep.
    checkpoint_callback = trainer.checkpoint_callback
    if checkpoint_callback is not None and checkpoint_callback.best_model_score is not None:
        metric_dict[checkpoint_callback.monitor] = checkpoint_callback.best_model_score

    return metric_dict, object_dict


@hydra.main(
    version_base="1.3",
    config_path=settings.CONFIG_DIR.as_posix(),
    config_name="train.yaml",
)
def main(cfg: DictConfig) -> float | None:
    """Main entry point for training.

    :param cfg: DictConfig configuration composed by Hydra.
    :return: Optional[float] with optimized metric value.
    """
    configure_runtime(cfg)

    # train the model
    metric_dict, _ = train(cfg)

    metric_value = get_metric_value(metric_dict=metric_dict, metric_name=cfg.get("optimized_metric"))

    # return optimized metric
    return metric_value


if __name__ == "__main__":
    main()
