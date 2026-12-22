import numpy as np
import pandas as pd
import pytest
import torch
from rdkit import Chem
from torch_geometric.data import Data

from ames import settings
from ames.paper_analysis import Bootstrap, atom_type, detection_mask, type_prior, versus


def test_bootstrap_resamples_molecules_and_recovers_the_mean():
    boot = Bootstrap(n_molecules=50, resamples=400, seed=0)
    assert boot.weights.sum(axis=1).tolist() == [50.0] * 400
    molecules = np.repeat(np.arange(50), 2)
    values = np.tile([0.0, 1.0], 50)
    samples = boot.samples(molecules, values)
    assert np.allclose(samples, 0.5)
    noisy = boot.samples(np.arange(50), np.arange(50, dtype=float))
    assert noisy.mean() == pytest.approx(24.5, abs=1.0)
    assert noisy.std() > 0


def test_versus_is_paired_on_the_same_pairs():
    table = pd.DataFrame(
        {
            "masks": "core",
            "name": "hit@1",
            "molecule": [0, 0, 1, 1, 2, 2],
            "group": "halide",
            "method": ["cam", "ig"] * 3,
            "value": [1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        }
    )
    result = versus(table, Bootstrap(3, 200, 0), ["masks", "name"])
    row = result.iloc[0]
    assert row["method"] == "ig" and row["difference"] == pytest.approx(-2 / 3)
    assert row["ci_high"] <= 0


def test_type_prior_counts_core_atoms_of_positive_molecules():
    halide = settings.SMARTS_NAMES.index("halide")
    mol = Chem.MolFromSmiles("CCl")
    y = torch.zeros(1, len(settings.SMARTS_NAMES))
    y[0, halide] = 1
    mask = torch.zeros(2, len(settings.SMARTS_NAMES), dtype=torch.int)
    mask[1, halide] = 1
    prior = type_prior([Data(smiles="CCl", y=y, mask=mask)])
    chlorine, carbon = (atom_type(atom) for atom in reversed(list(mol.GetAtoms())))
    assert prior[halide][chlorine] == 1.0 and prior[halide][carbon] == 0.0
    assert prior[0 if halide else 1] == {}


def test_detection_mask_includes_the_carbon_bearing_the_halogen():
    halide = settings.SMARTS_NAMES.index("halide")
    assert detection_mask(Chem.MolFromSmiles("CCCl"), halide).tolist() == [0, 1, 1]
