from importlib.util import find_spec

from hydra import compose, initialize_config_dir

from ames import settings


def compose_train(*overrides):
    with initialize_config_dir(config_dir=str(settings.CONFIG_DIR), version_base="1.3"):
        return compose(config_name="train", overrides=list(overrides), return_hydra_config=True)


def compose_eval(*overrides):
    with initialize_config_dir(config_dir=str(settings.CONFIG_DIR), version_base="1.3"):
        return compose(config_name="eval", overrides=list(overrides), return_hydra_config=True)


def compose_analyze(*overrides):
    with initialize_config_dir(config_dir=str(settings.CONFIG_DIR), version_base="1.3"):
        return compose(config_name="analyze", overrides=list(overrides), return_hydra_config=True)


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

    assert set(cfg.model.mp_params) == {"num_layers", "dim_embedding", "self_contribution", "readout"}
    assert cfg.model.mp_params.self_contribution is True
    assert cfg.model.mp_params.readout == "all"


def test_optuna_uses_the_validation_contract_and_log_lr_search():
    cfg = compose_train("tuner=optuna")

    assert cfg.optimized_metric == "val/f1"
    assert cfg.hydra.sweeper.direction == "maximize"
    assert cfg.hydra.sweeper.params["model.opt_params.lr"] == (
        "tag(log, interval(0.0001, 0.01))"
    )


def test_tensorboard_backend_is_installed():
    assert find_spec("tensorboard") is not None


def test_analysis_config_requires_explicit_checkpoint():
    checkpoint = "/tmp/logs/train/runs/2026-12-22_01-02-03/checkpoints/epoch_001.ckpt"
    cfg = compose_analyze(f"ckpt_path={checkpoint}")

    assert cfg.ckpt_path == checkpoint
    assert cfg.partition == "test"
    assert cfg.batch_size == 512
    assert cfg.device is None
    assert "use_cache" not in cfg
    assert cfg.hydra.run.dir.endswith("/analyze/runs/2026-12-22_01-02-03-test")
    assert cfg.hydra.job.chdir is False


def test_analysis_run_name_keeps_multirun_trials_distinct():
    checkpoint = "/tmp/logs/train/multiruns/2026-12-22_01-02-03/7/checkpoints/epoch.ckpt"

    assert settings.checkpoint_run_name(checkpoint) == "2026-12-22_01-02-03-7"


def test_training_budget_lets_early_stopping_decide():
    cfg = compose_train()

    assert cfg.trainer.max_epochs >= 100
    assert cfg.callbacks.early_stopping.patience < cfg.trainer.max_epochs


def test_paper_experiment_selects_the_reported_architecture():
    cfg = compose_train("+experiment=paper")

    assert cfg.model.mp_params.self_contribution is True
    assert cfg.model.mp_params.readout == "all"
    assert cfg.model.mp_params.num_layers == 2
    assert cfg.model.mp_params.dim_embedding == 64
    assert cfg.trainer.precision == "16-mixed"
    assert cfg.seed == 1234


def test_eval_config_has_no_model_group():
    # The architecture must come from the checkpoint, not from config.
    cfg = compose_eval("ckpt_path=/tmp/model.ckpt")

    assert "model" not in cfg
