from pathlib import Path
import lightning as L
import torch
import pandas as pd
from hydra.core.hydra_config import HydraConfig
from torch import nn
from torchmetrics import MaxMetric, MeanMetric, Accuracy, F1Score, Precision, Recall, MetricCollection

from .conv import MPNetwork
from ames.datamodule.utils import COLNAMES


def build_metrics_dict(stage):
    return MetricCollection(
        {
            f"{stage}/acc": Accuracy(task="multilabel", num_labels=10),
            f"{stage}/f1": F1Score(task="multilabel", num_labels=10),
            f"{stage}/prec": Precision(task="multilabel", num_labels=10),
            f"{stage}/rec": Recall(task="multilabel", num_labels=10),
        }
    )


class Model(L.LightningModule):
    def __init__(
        self,
        model_params: dict,
        opt_params: dict,
        sched_params: dict | None,
    ):
        super().__init__()
        self.model_params = model_params
        self.opt_params = opt_params
        self.sched_params = sched_params
        self.model = MPNetwork(**model_params)
        self.criterion = nn.BCEWithLogitsLoss()
        self.save_hyperparameters()

        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()

        self.train_metrics = build_metrics_dict(stage="train")
        self.val_metrics = build_metrics_dict(stage="val")
        self.test_metrics = build_metrics_dict(stage="test")
        self.best_metric = MaxMetric()

        self.predictions = {"train": {}, "val": {}, "test": {}}

    def forward(self, data):
        return self.model(data.x, data.edge_index, data.edge_attr, data.batch)

    def _shared_eval_step(self, data, stage="train"):
        output = self(data)
        loss = self.criterion(output, data.y)

        stage_loss = getattr(self, f"{stage}_loss")
        stage_loss(loss)
        self.log(f"{stage}/loss", stage_loss, on_step=True, on_epoch=False, prog_bar=True)

        preds = torch.sigmoid(output.detach()).round().int()
        metrics = getattr(self, f"{stage}_metrics")
        results = metrics(preds, data.y)
        self._log_metrics(results)

        return loss

    def _log_metrics(self, metrics):
        # bs = self.trainer.datamodule.dataloader_params["batch_size"]  # type: ignore
        self.log_dict(metrics, on_step=False, on_epoch=True, prog_bar=True)  # , batch_size=bs)

    def on_train_start(self) -> None:
        """Lightning hook that is called when training begins."""
        # by default lightning executes validation step sanity checks before training starts,
        # so it's worth to make sure validation metrics don't store results from these checks
        self.best_metric.reset()

    def training_step(self, data, batch_idx):
        loss = self._shared_eval_step(data, stage="train")
        return loss

    def on_train_epoch_end(self):
        self.train_metrics.reset()

    def validation_step(self, data, batch_idx):
        loss = self._shared_eval_step(data, stage="val")
        return loss

    def on_validation_epoch_end(self) -> None:
        "Lightning hook that is called when a validation epoch ends."
        metrics = self.val_metrics.compute()  # get current
        # print(metrics)
        self.best_metric(metrics["val/f1"])  # update best so far
        # log `val_acc_best` as a value through `.compute()` method, instead of as a metric object
        # otherwise metric would be reset by lightning after each epoch
        best = self.best_metric.compute()
        self.log("val/best_metric", best, on_step=False, on_epoch=True, sync_dist=True, prog_bar=True)
        self.val_metrics.reset()

    def test_step(self, data, batch_idx):
        loss = self._shared_eval_step(data, stage="test")
        return loss

    def on_test_epoch_end(self):
        self.test_metrics.reset()

    def predict_step(self, data, batch_idx, dataloader_idx):
        output = self(data)
        preds = torch.sigmoid(output).round().int()

        stage = list(self.predictions.keys())[dataloader_idx]
        for s, p in zip(data.smiles, preds.cpu().numpy()):
            self.predictions[stage][s] = p

    def on_predict_end(self):
        output_dir = Path(HydraConfig.get().runtime.output_dir)

        for stage in self.predictions:
            df = pd.DataFrame.from_dict(self.predictions[stage], orient="index")
            df = df.reset_index()
            df.columns = COLNAMES
            df.to_csv(output_dir / "csv" / f"{stage}_predictions.csv", index=False)

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.model.parameters(), **self.opt_params)
        if self.sched_params is not None:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **self.sched_params)
            lr_scheduler = {"scheduler": scheduler, "monitor": "val/best_metric"}
            return {"optimizer": optimizer, "lr_scheduler": lr_scheduler}
        return optimizer
