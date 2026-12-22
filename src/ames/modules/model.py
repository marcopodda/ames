import lightning as L
import torch
from torch import nn
from torchmetrics import (
    AUROC,
    Accuracy,
    AveragePrecision,
    F1Score,
    MetricCollection,
    Precision,
    Recall,
)

from ames import settings
from ames.datamodule.features import NUM_EDGE_FEATURES, NUM_NODE_FEATURES

from .conv import MPNetwork, classify_logits

STRUCTURAL_DIMENSIONS = {
    "dim_nodes": NUM_NODE_FEATURES,
    "dim_edges": NUM_EDGE_FEATURES,
    "dim_output": settings.NUM_LABELS,
}


def complete_mp_params(mp_params: dict) -> dict:
    """Add fixed graph dimensions and reject incompatible checkpoint/config values."""
    incompatible = {}
    for name, expected in STRUCTURAL_DIMENSIONS.items():
        value = mp_params.get(name, expected)
        if value != expected:
            incompatible[name] = value
    if incompatible:
        raise ValueError(f"incompatible structural model dimensions: {incompatible}")
    return {**mp_params, **STRUCTURAL_DIMENSIONS}


def checkpoint_mp_params(checkpoint_path) -> dict:
    """Return the completed architecture parameters stored in a checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
    hyperparameters = checkpoint.get("hyper_parameters", {})
    if "mp_params" not in hyperparameters:
        raise ValueError(f"checkpoint has no saved mp_params: {checkpoint_path}")
    return complete_mp_params(dict(hyperparameters["mp_params"]))


def require_matching_architecture(mp_params: dict, checkpoint_path) -> None:
    """Fail when a configured architecture differs from the checkpoint's.

    Some options (for example ``self_contribution``) add no parameters, so a
    state dict loads without error into the wrong architecture.
    """
    defaults = {"self_contribution": True, "readout": "all"}
    configured = {**defaults, **complete_mp_params(dict(mp_params))}
    saved = {**defaults, **checkpoint_mp_params(checkpoint_path)}
    keys = set(configured) | set(saved)
    differences = {
        key: {"config": configured.get(key), "checkpoint": saved.get(key)}
        for key in sorted(keys)
        if configured.get(key) != saved.get(key)
    }
    if differences:
        raise ValueError(f"model config does not match checkpoint {checkpoint_path}: {differences}")


def build_metrics(stage: str, num_labels: int) -> tuple[MetricCollection, MetricCollection]:
    classification = MetricCollection({
        f"{stage}/acc": Accuracy(task="multilabel", num_labels=num_labels, average="macro"),
        f"{stage}/f1": F1Score(task="multilabel", num_labels=num_labels, average="macro"),
        f"{stage}/prec": Precision(task="multilabel", num_labels=num_labels, average="macro"),
        f"{stage}/rec": Recall(task="multilabel", num_labels=num_labels, average="macro"),
    })
    ranking = MetricCollection({
        f"{stage}/ap": AveragePrecision(task="multilabel", num_labels=num_labels, average="macro"),
        f"{stage}/auroc": AUROC(task="multilabel", num_labels=num_labels, average="macro"),
    })
    return classification, ranking


class Model(L.LightningModule):
    def __init__(
        self,
        mp_params: dict,
        opt_params: dict,
        sched_params: dict | None,
    ) -> None:
        super().__init__()
        self.mp_params = complete_mp_params(mp_params)
        self.opt_params = opt_params
        self.sched_params = sched_params
        self.mpnet = MPNetwork(**self.mp_params)
        self.criterion = nn.BCEWithLogitsLoss()
        self.save_hyperparameters()

        num_labels = self.mp_params["dim_output"]
        for stage in ("train", "val", "test"):
            metrics, ranking_metrics = build_metrics(stage, num_labels)
            setattr(self, f"{stage}_metrics", metrics)
            setattr(self, f"{stage}_ranking_metrics", ranking_metrics)

    def forward(self, data):
        return self.mpnet(data.x, data.edge_index, data.edge_attr, data.batch)

    def _shared_eval_step(self, data, stage="train"):
        logits = self(data)
        loss = self.criterion(logits, data.y)

        self.log(
            f"{stage}/loss",
            loss,
            on_step=stage == "train",
            on_epoch=True,
            prog_bar=True,
            batch_size=data.num_graphs,
        )

        logits = logits.detach()
        predictions = classify_logits(logits)
        targets = data.y.int()
        metrics = getattr(self, f"{stage}_metrics")
        metrics.update(predictions, targets)
        self.log_dict(metrics, on_step=False, on_epoch=True, prog_bar=True)
        ranking_metrics = getattr(self, f"{stage}_ranking_metrics")
        ranking_metrics.update(logits, targets)
        self.log_dict(ranking_metrics, on_step=False, on_epoch=True)

        return loss

    def training_step(self, data, batch_idx):
        loss = self._shared_eval_step(data, stage="train")
        return loss

    def validation_step(self, data, batch_idx):
        loss = self._shared_eval_step(data, stage="val")
        return loss

    def test_step(self, data, batch_idx):
        loss = self._shared_eval_step(data, stage="test")
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), **self.opt_params)
        if self.sched_params is not None:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **self.sched_params)
            lr_scheduler = {"scheduler": scheduler, "monitor": "val/loss"}
            return {"optimizer": optimizer, "lr_scheduler": lr_scheduler}
        return optimizer
