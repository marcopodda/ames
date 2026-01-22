from typing import Any
import torch
from torch_geometric.data import Data


x_map: dict[str, list[Any]] = {
    "atomic_num": [6, 7, 8, 9, 15, 16, 17, 35, 53],
    "chirality": ["CHI_UNSPECIFIED", "CHI_TETRAHEDRAL_CW", "CHI_TETRAHEDRAL_CCW"],
    "hybridization": ["SP", "SP2", "SP3", "SP3D"],
    "is_aromatic": [False, True],
    "is_in_ring": [False, True],
}

e_map: dict[str, list[Any]] = {
    "bond_type": ["SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"],
    "stereo": ["STEREONONE", "STEREOZ", "STEREOE"],
    "is_conjugated": [False, True],
}

all_maps = x_map | e_map


def _onehot_encode(name, value):
    values = all_maps[name]
    onehot = [0] * len(values)
    onehot[values.index(value)] = 1
    return onehot


def _clip(value, min_value=-3, max_value=3):
    if value < min_value:
        return min_value
    if value > max_value:
        return max_value
    return value


def from_rdmol(mol: Any) -> Data:
    r"""Converts a :class:`rdkit.Chem.Mol` instance to a
    :class:`torch_geometric.data.Data` instance.

    Args:
        mol (rdkit.Chem.Mol): The :class:`rdkit` molecule.
    """
    from rdkit import Chem

    from torch_geometric.data import Data

    assert isinstance(mol, Chem.Mol)

    xs: list[list[int]] = []
    for atom in mol.GetAtoms():
        row: list[int] = []
        row.extend(_onehot_encode("atomic_num", atom.GetAtomicNum()))
        row.extend(_onehot_encode("chirality", str(atom.GetChiralTag())))
        row.append(atom.GetDegree())
        row.append(_clip(atom.GetFormalCharge()))
        row.append(atom.GetTotalNumHs())
        row.append(atom.GetNumRadicalElectrons())
        row.extend(_onehot_encode("hybridization", str(atom.GetHybridization())))
        row.append(int(atom.GetIsAromatic()))
        row.append(int(atom.IsInRing()))
        xs.append(row)

    x = torch.tensor(xs, dtype=torch.float).view(-1, 22)

    edge_indices, edge_attrs = [], []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()

        e = []
        e.extend(_onehot_encode("bond_type", str(bond.GetBondType())))
        e.extend(_onehot_encode("stereo", str(bond.GetStereo())))
        e.append(int(bond.GetIsConjugated()))

        edge_indices += [[i, j], [j, i]]
        edge_attrs += [e, e]

    edge_index = torch.tensor(edge_indices)
    edge_index = edge_index.t().to(torch.long).view(2, -1)

    edge_attr = torch.tensor(edge_attrs, dtype=torch.float).view(-1, 8)

    if edge_index.numel() > 0:  # Sort indices.
        perm = (edge_index[0] * x.size(0) + edge_index[1]).argsort()
        edge_index, edge_attr = edge_index[:, perm], edge_attr[perm]

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


def from_smiles(
    smiles: str,
    with_hydrogen: bool = False,
    kekulize: bool = False,
) -> Data:
    r"""Converts a SMILES string to a :class:`torch_geometric.data.Data`
    instance.

    Args:
        smiles (str): The SMILES string.
        with_hydrogen (bool, optional): If set to :obj:`True`, will store
            hydrogens in the molecule graph. (default: :obj:`False`)
        kekulize (bool, optional): If set to :obj:`True`, converts aromatic
            bonds to single/double bonds. (default: :obj:`False`)
    """
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")  # type: ignore[attr-defined]

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        mol = Chem.MolFromSmiles("")
    if with_hydrogen:
        mol = Chem.AddHs(mol)
    if kekulize:
        Chem.Kekulize(mol)

    data = from_rdmol(mol)
    data.smiles = smiles
    return data
