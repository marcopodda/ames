from unittest.mock import patch

import pytest
import torch
from omegaconf import OmegaConf

from ames.utils import (
    get_metric_value,
    instantiate_callbacks,
    instantiate_loggers,
    log_hyperparameters,
    task_wrapper,
)


def test_task_wrapper_preserves_failure_for_optuna():
    failure = RuntimeError("invalid trial")
    cfg = OmegaConf.create({"paths": {"output_dir": "run"}})

    @task_wrapper
    def task(cfg):
        raise failure

    with pytest.raises(RuntimeError) as caught:
        task(cfg)

    assert caught.value is failure
    assert task.__name__ == "task"


def test_metric_value_accepts_tensors_and_python_numbers():
    assert get_metric_value({"score": torch.tensor(0.75)}, "score") == 0.75
    assert get_metric_value({"score": 0.5}, "score") == 0.5
    assert get_metric_value({}, None) is None


def test_missing_optimized_metric_is_a_configuration_error():
    with pytest.raises(KeyError, match="val/f1"):
        get_metric_value({}, "val/f1")


@pytest.mark.parametrize("instantiate", [instantiate_callbacks, instantiate_loggers])
def test_instantiators_reject_malformed_entries(instantiate):
    config = OmegaConf.create({"broken": {"monitor": "val/f1"}})

    with pytest.raises(ValueError, match="must define _target_"):
        instantiate(config)


@patch("ames.utils.instantiate.hydra.utils.instantiate", side_effect=lambda config: config._target_)
def test_callback_instantiation_skips_only_explicit_nulls(instantiate):
    config = OmegaConf.create({"disabled": None, "active": {"_target_": "package.Callback"}})

    callbacks = instantiate_callbacks(config)

    assert callbacks == ["package.Callback"]
    instantiate.assert_called_once()


def test_hyperparameter_logging_uses_explicit_inputs():
    class Logger:
        def log_hyperparams(self, values):
            self.values = values

    logger = Logger()
    trainer = type("Trainer", (), {"loggers": [logger]})()
    model = torch.nn.Linear(3, 2)
    cfg = OmegaConf.create({"model": {"width": 3}, "datamodule": {}, "trainer": {}})

    log_hyperparameters(cfg, model, trainer)

    assert logger.values["model"] == {"width": 3}
    assert logger.values["model/params/total"] == 8
    assert logger.values["model/params/trainable"] == 8
    assert logger.values["model/params/non_trainable"] == 0
