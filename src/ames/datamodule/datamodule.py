import lightning as L
from torch_geometric.loader import DataLoader

from ames import settings

from .dataset import MolDataset
from .features import NUM_EDGE_FEATURES, NUM_NODE_FEATURES


class DataModule(L.LightningDataModule):
    def __init__(
        self,
        dataloader_params: dict,
        data_dir: str,
    ) -> None:
        super().__init__()
        self.dataloader_params = dataloader_params
        self.data_dir = data_dir
        self.save_hyperparameters()

    @property
    def num_edge_features(self) -> int:
        return NUM_EDGE_FEATURES

    @property
    def num_node_features(self) -> int:
        return NUM_NODE_FEATURES

    @property
    def num_classes(self) -> int:
        return settings.NUM_LABELS

    def setup(self, stage: str | None = None) -> None:
        if stage in (None, "fit", "predict"):
            if not hasattr(self, "data_train"):
                self.data_train = MolDataset(partition="train", root=self.data_dir)
                self.data_val = MolDataset(partition="validation", root=self.data_dir)

        if stage in (None, "test", "predict") and not hasattr(self, "data_test"):
            self.data_test = MolDataset(partition="test", root=self.data_dir)

    def train_dataloader(self):
        return DataLoader(self.data_train, shuffle=True, **self.dataloader_params)

    def val_dataloader(self):
        return DataLoader(self.data_val, shuffle=False, **self.dataloader_params)

    def test_dataloader(self):
        return DataLoader(self.data_test, shuffle=False, **self.dataloader_params)

    def predict_dataloader(self):
        return [
            DataLoader(self.data_train, shuffle=False, **self.dataloader_params),
            DataLoader(self.data_val, shuffle=False, **self.dataloader_params),
            DataLoader(self.data_test, shuffle=False, **self.dataloader_params),
        ]
