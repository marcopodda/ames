from pathlib import Path

import pandas as pd
import torch
from rdkit import Chem
from torch_geometric.data import InMemoryDataset

from .. import settings
from .features import from_rdmol
from .masks import compute_masks


class MolDataset(InMemoryDataset):
    PARTITIONS = frozenset({"train", "validation", "test"})
    CACHE_VERSION = 3

    def __init__(self, partition: str, root: str | Path | None = None) -> None:
        if partition not in self.PARTITIONS:
            raise ValueError(f"partition must be one of {sorted(self.PARTITIONS)}")
        self.partition = partition

        path = settings.DATA_DIR / "ames" if root is None else Path(root)
        super().__init__(root=path.as_posix())

        self.load(self.processed_paths[0])

    @property
    def raw_file_names(self):
        return [f"{self.partition}.csv"]

    @property
    def processed_file_names(self):
        # Bump CACHE_VERSION whenever graph construction or masks change.
        return [f"{self.partition}-v{self.CACHE_VERSION}.pt"]

    def download(self):
        raise FileNotFoundError(f"dataset file not found: {self.raw_paths[0]}")

    def process(self) -> None:
        df = pd.read_csv(self.raw_paths[0])
        expected_columns = ["smiles", *settings.SMARTS_NAMES]
        if df.columns.tolist() != expected_columns:
            raise ValueError(f"expected CSV columns {expected_columns}, got {df.columns.tolist()}")
        if df.empty:
            raise ValueError(f"dataset is empty: {self.raw_paths[0]}")
        if df["smiles"].isna().any():
            raise ValueError("smiles column contains missing values")
        target_frame = df.loc[:, list(settings.SMARTS_NAMES)]
        if target_frame.isna().any().any():
            raise ValueError("target columns contain missing values")
        if not target_frame.isin((0, 1)).all().all():
            raise ValueError("targets must be binary values (0 or 1)")

        data_list = []
        for row, (smiles, target) in enumerate(
            zip(df["smiles"], target_frame.to_numpy(), strict=True), start=2
        ):
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise ValueError(f"invalid SMILES at CSV row {row}: {smiles!r}")
            try:
                data = from_rdmol(mol)
                data["mask"] = compute_masks(mol)
            except (TypeError, ValueError) as error:
                raise ValueError(f"failed to process CSV row {row}: {smiles!r}") from error
            data["smiles"] = smiles
            data["y"] = torch.as_tensor(target, dtype=torch.float).unsqueeze(0)
            data_list.append(data)

        self.save(data_list, self.processed_paths[0])
