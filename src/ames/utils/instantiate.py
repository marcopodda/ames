import hydra
from lightning import Callback
from lightning.pytorch.loggers import Logger
from omegaconf import DictConfig

from .ranked_logger import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)


def instantiate_callbacks(callbacks_cfg: DictConfig | None) -> list[Callback]:
    """Instantiate every non-null callback configuration."""
    if not callbacks_cfg:
        return []
    if not isinstance(callbacks_cfg, DictConfig):
        raise TypeError("callbacks config must be a DictConfig")

    callbacks = []
    for name, config in callbacks_cfg.items():
        if config is None:
            continue
        if not isinstance(config, DictConfig) or "_target_" not in config:
            raise ValueError(f"callback {name!r} must define _target_")
        log.info(f"Instantiating callback <{config._target_}>")
        callbacks.append(hydra.utils.instantiate(config))
    return callbacks


def instantiate_loggers(logger_cfg: DictConfig | None) -> list[Logger]:
    """Instantiate every non-null logger configuration."""
    if not logger_cfg:
        return []
    if not isinstance(logger_cfg, DictConfig):
        raise TypeError("logger config must be a DictConfig")

    loggers = []
    for name, config in logger_cfg.items():
        if config is None:
            continue
        if not isinstance(config, DictConfig) or "_target_" not in config:
            raise ValueError(f"logger {name!r} must define _target_")
        log.info(f"Instantiating logger <{config._target_}>")
        loggers.append(hydra.utils.instantiate(config))
    return loggers
