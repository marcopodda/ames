import lightning as L
from torch_geometric.loader import DataLoader


from .dataset import MolDataset


class DataModule(L.LightningDataModule):
    def __init__(
        self,
        dataloader_params: dict,
    ):
        super().__init__()
        self.dataloader_params = dataloader_params
        self.save_hyperparameters()

    @property
    def num_edge_features(self):
        return self.data_train.num_edge_features

    @property
    def num_node_features(self):
        return self.data_train.num_node_features

    @property
    def num_classes(self):
        return self.data_train.num_classes

    def setup(self, stage: str):
        # Assign train/val datasets for use in dataloaders
        if stage == "fit" or stage == "predict":
            self.data_train = MolDataset(partition="train")
            self.data_val = MolDataset(partition="validation")

        # Assign test dataset for use in dataloader(s)
        if stage == "test" or stage == "predict":
            self.data_test = MolDataset(partition="test")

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
