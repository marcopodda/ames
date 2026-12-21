from unittest.mock import patch

import pytest
import pandas as pd
import torch
from rdkit import Chem
from torch_geometric.data import Batch

from ames import settings
from ames.datamodule.datamodule import DataModule
from ames.datamodule.dataset import MolDataset, preprocessing_key, stereo_free_smiles, train_overlap
from ames.datamodule.features import from_smiles
from ames.datamodule.masks import CORE_QUERIES, QUERIES, compute_masks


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
    assert len(CORE_QUERIES) == settings.NUM_LABELS
    assert all(query is not None for query in QUERIES)
    assert all(query is not None for query in CORE_QUERIES)


def test_amine_detection_uses_explicit_hydrogens_but_masks_only_nitrogen():
    mol = Chem.MolFromSmiles("CN")

    mask = compute_masks(mol)[:, settings.SMARTS_NAMES.index("amine")]

    assert torch.equal(mask, torch.tensor([0, 1], dtype=torch.int))


def test_nitro_core_masks_nitrogen_and_oxygens_not_attachment_carbon():
    mol = Chem.MolFromSmiles("c1ccccc1[N+](=O)[O-]")

    masks = compute_masks(mol)
    nitro = masks[:, settings.SMARTS_NAMES.index("nitro")].bool()
    arene = masks[:, settings.SMARTS_NAMES.index("arene")].bool()
    nitro_symbols = {
        atom.GetSymbol() for atom, selected in zip(mol.GetAtoms(), nitro, strict=True) if selected
    }

    assert nitro.sum() == 3
    assert nitro_symbols == {"N", "O"}
    assert not torch.logical_and(nitro, arene).any()


def test_extended_hydroxyl_detection_excludes_carboxylic_acid_oh():
    mol = Chem.MolFromSmiles("CC(=O)O")

    masks = compute_masks(mol)

    assert masks[:, settings.SMARTS_NAMES.index("carboxylic_acid")].sum() == 3
    assert masks[:, settings.SMARTS_NAMES.index("hydroxyl")].sum() == 0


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


def test_processed_filename_carries_the_preprocessing_key(tmp_path):
    write_dataset_csv(tmp_path)

    dataset = MolDataset("train", root=tmp_path)

    assert dataset.processed_file_names == [
        f"train-v{MolDataset.CACHE_VERSION}-{preprocessing_key()}.pt"
    ]
    assert len(preprocessing_key()) == 10


def test_train_overlap_flags_stereoisomers_of_training_molecules(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    pd.DataFrame({"smiles": ["C[C@H](N)O", "CCO"]}).to_csv(raw_dir / "train.csv", index=False)

    flags = train_overlap(["C[C@@H](N)O", "CC(N)O", "CCCO"], root=tmp_path)

    assert flags == [True, True, False]
    assert stereo_free_smiles("C[C@@H](N)O") == stereo_free_smiles("C[C@H](N)O")
