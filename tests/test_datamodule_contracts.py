from unittest.mock import patch

import pytest
import pandas as pd
import torch
from rdkit import Chem
from torch_geometric.data import Batch

from ames import settings
from ames.datamodule.datamodule import DataModule
from ames.datamodule.dataset import MolDataset
from ames.datamodule.features import from_smiles
from ames.datamodule.masks import QUERIES, compute_masks


def test_from_smiles_builds_expected_graph_contract():
    graph = from_smiles("CCO")

    assert graph.smiles == "CCO"
    assert graph.x.shape == (3, 22)
    assert graph.edge_index.shape == (2, 4)
    assert graph.edge_attr.shape == (4, 8)
    assert set(map(tuple, graph.edge_index.t().tolist())) == {
        (0, 1),
        (1, 0),
        (1, 2),
        (2, 1),
    }


def test_from_smiles_rejects_invalid_input():
    with pytest.raises(ValueError, match="invalid SMILES"):
        from_smiles("not a molecule")


def test_isolated_atom_has_empty_edge_features():
    graph = from_smiles("Cl")

    assert graph.edge_index.shape == (2, 0)
    assert graph.edge_attr.shape == (0, 8)


def test_compute_masks_follows_the_public_label_order():
    graph = from_smiles("c1ccccc1")
    graph.y = torch.zeros((1, len(settings.SMARTS_NAMES)))

    mask = compute_masks(Chem.MolFromSmiles(graph.smiles))

    assert settings.SMARTS_NAMES == (
        "halide",
        "amine",
        "carboxylic_esters",
        "ketone",
        "ether",
        "carboxylic_acid",
        "arene",
        "carboxylic_amides",
        "nitro",
        "hydroxyl",
    )
    assert mask.shape == (graph.num_nodes, len(settings.SMARTS_NAMES))
    assert torch.equal(mask[:, settings.SMARTS_NAMES.index("arene")], torch.ones(6, dtype=torch.int))
    assert mask.sum() == 6


def test_all_smarts_patterns_compile():
    assert len(QUERIES) == settings.NUM_LABELS
    assert all(query is not None for query in QUERIES)


def test_datamodule_dimensions_do_not_require_setup():
    datamodule = DataModule(dataloader_params={"batch_size": 2}, data_dir="unused")

    assert datamodule.num_node_features == 22
    assert datamodule.num_edge_features == 8
    assert datamodule.num_classes == settings.NUM_LABELS


@patch("ames.datamodule.datamodule.MolDataset")
def test_setup_none_initializes_each_split_once(dataset):
    datamodule = DataModule(dataloader_params={"batch_size": 2}, data_dir="data")

    datamodule.setup(None)
    datamodule.setup(None)

    assert dataset.call_count == 3
    dataset.assert_any_call(partition="train", root="data")
    dataset.assert_any_call(partition="validation", root="data")
    dataset.assert_any_call(partition="test", root="data")


@patch("ames.datamodule.datamodule.MolDataset")
def test_test_setup_does_not_load_training_data(dataset):
    datamodule = DataModule(dataloader_params={"batch_size": 2}, data_dir="data")

    datamodule.setup("test")

    dataset.assert_called_once_with(partition="test", root="data")


def write_dataset_csv(root, target_value=0):
    raw_dir = root / "raw"
    raw_dir.mkdir(parents=True)
    row = {"smiles": "CCO", **dict.fromkeys(settings.SMARTS_NAMES, target_value)}
    pd.DataFrame([row]).to_csv(raw_dir / "train.csv", index=False)


def test_processed_dataset_preserves_multilabel_batch_shapes(tmp_path):
    write_dataset_csv(tmp_path)

    dataset = MolDataset("train", root=tmp_path)
    batch = Batch.from_data_list([dataset[0], dataset[0]])

    assert dataset[0].y.shape == (1, settings.NUM_LABELS)
    assert dataset[0].mask.shape == (3, settings.NUM_LABELS)
    assert batch.y.shape == (2, settings.NUM_LABELS)


def test_dataset_rejects_non_binary_targets(tmp_path):
    write_dataset_csv(tmp_path, target_value=2)

    with pytest.raises(ValueError, match="targets must be binary"):
        MolDataset("train", root=tmp_path)
