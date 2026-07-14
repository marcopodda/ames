from importlib.util import find_spec

from hydra import compose, initialize_config_dir

from ames import settings


def compose_train(*overrides):
    with initialize_config_dir(config_dir=str(settings.CONFIG_DIR), version_base="1.3"):
        return compose(config_name="train", overrides=list(overrides), return_hydra_config=True)


def test_default_training_config_is_portable_and_reproducible():
    cfg = compose_train()

    assert cfg.seed == 1234
    assert cfg.trainer.accelerator == "auto"
    assert cfg.trainer.devices == 1
    assert cfg.hydra.job.chdir is False
    assert cfg.print_config is True


def test_scheduler_runs_before_early_stopping():
    cfg = compose_train()

    assert cfg.model.sched_params.patience < cfg.callbacks.early_stopping.patience
    assert cfg.model.sched_params.mode == "min"
    assert cfg.callbacks.model_checkpoint.monitor == "val/f1"
    assert cfg.callbacks.early_stopping.monitor == "val/f1"


def test_structural_model_dimensions_are_not_hydra_options():
    cfg = compose_train()

    assert set(cfg.model.mp_params) == {"num_layers", "dim_embedding", "self_contribution"}
    assert cfg.model.mp_params.self_contribution is False


def test_optuna_uses_the_validation_contract_and_log_lr_search():
    cfg = compose_train("tuner=optuna")

    assert cfg.optimized_metric == "val/f1"
    assert cfg.hydra.sweeper.direction == "maximize"
    assert cfg.hydra.sweeper.params["model.opt_params.lr"] == (
        "tag(log, interval(0.0001, 0.01))"
    )


def test_tensorboard_backend_is_installed():
    assert find_spec("tensorboard") is not None
