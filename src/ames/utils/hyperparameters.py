from typing import Any

from lightning_utilities.core.rank_zero import rank_zero_only
from omegaconf import DictConfig, OmegaConf


@rank_zero_only
def log_hyperparameters(cfg: DictConfig, model: Any, trainer: Any) -> None:
    """Log resolved experiment settings and model parameter counts."""
    if not trainer.loggers:
        return

    resolved = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(resolved, dict):
        raise TypeError("experiment config must resolve to a mapping")

    hparams = {
        "model": resolved.get("model"),
        "datamodule": resolved.get("datamodule"),
        "trainer": resolved.get("trainer"),
        "callbacks": resolved.get("callbacks"),
        "print_config": resolved.get("print_config"),
        "tuner": resolved.get("tuner"),
        "task_name": resolved.get("task_name"),
        "ckpt_path": resolved.get("ckpt_path"),
        "seed": resolved.get("seed"),
        "model/params/total": sum(parameter.numel() for parameter in model.parameters()),
        "model/params/trainable": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
        "model/params/non_trainable": sum(
            parameter.numel() for parameter in model.parameters() if not parameter.requires_grad
        ),
    }
    for logger in trainer.loggers:
        logger.log_hyperparams(hparams)
