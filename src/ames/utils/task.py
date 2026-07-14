from functools import wraps
from typing import Any, Callable

from omegaconf import DictConfig

from .config_display import print_config_tree
from .ranked_logger import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)


def configure_runtime(cfg: DictConfig) -> None:
    """Apply optional command-line presentation settings."""
    if cfg.get("print_config"):
        print_config_tree(cfg, resolve=True)


def task_wrapper(task_func: Callable) -> Callable:
    """Log the run directory without interfering with task exceptions.

    Exceptions deliberately propagate unchanged so Hydra/Optuna can mark failed
    trials correctly.
    """

    @wraps(task_func)
    def wrapped(cfg: DictConfig):
        try:
            return task_func(cfg=cfg)
        finally:
            log.info(f"Output dir: {cfg.paths.output_dir}")

    return wrapped


def get_metric_value(metric_dict: dict[str, Any], metric_name: str | None) -> float | None:
    """Return a configured scalar metric for Hydra/Optuna."""
    if not metric_name:
        return None
    if metric_name not in metric_dict:
        raise KeyError(f"metric {metric_name!r} was not logged")

    value = float(metric_dict[metric_name])
    log.info(f"Retrieved metric value: {metric_name}={value}")
    return value
