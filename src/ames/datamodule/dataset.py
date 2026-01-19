import pandas as pd
import torch

from torch_geometric.data import InMemoryDataset
from torch_geometric.utils import from_smiles

from .. import settings


class MolDataset(InMemoryDataset):
    def __init__(self, partition: str):
        self.partition = partition

        path = settings.DATA_DIR / "ames"
        super().__init__(root=path.as_posix())

        self.load(self.processed_paths[0])

        self._num_edge_features = None
        self._num_node_features = None

    @property
    def raw_file_names(self):
        return [f"{self.partition}.csv"]

    @property
    def processed_file_names(self):
        return [f"{self.partition}.pt"]

    def download(self):
        pass

    @property
    def num_edge_features(self):
        if self._num_edge_features is None:
            self._num_edge_features = self[0].edge_attr.size(1)  # type: ignore
        return self._num_edge_features

    @property
    def num_node_features(self):
        if self._num_node_features is None:
            self._num_node_features = self[0].x.size(1)  # type: ignore
        return self._num_node_features

    def process(self):
        df = pd.read_csv(self.raw_paths[0])
        smiles = df["smiles"].tolist()
        targets = df.drop(columns="smiles").values

        data_list = []
        for s, t in zip(smiles, targets):
            data = from_smiles(s)
            data["x"] = data["x"].float()
            data["edge_attr"] = data["edge_attr"].float()
            data["edge_index"] = data["edge_index"].long()
            data["y"] = torch.tensor(t.reshape(1, -1), dtype=torch.float)
            data_list.append(data)

        self.save(data_list, self.processed_paths[0])
