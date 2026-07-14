import torch
from rdkit import Chem

from ames import settings

QUERIES = tuple(Chem.MolFromSmarts(smarts) for smarts in settings.SMARTS.values())
if any(query is None for query in QUERIES):
    invalid = [name for name, query in zip(settings.SMARTS_NAMES, QUERIES) if query is None]
    raise ValueError(f"invalid SMARTS patterns: {invalid}")


def compute_masks(mol: Chem.Mol) -> torch.Tensor:
    """Return atom membership in each ordered SMARTS query."""
    all_masks = []
    for query in QUERIES:
        mask = torch.zeros(mol.GetNumAtoms(), dtype=torch.int)
        matches = mol.GetSubstructMatches(query, uniquify=False, useChirality=False)
        atoms = {atom for match in matches for atom in match}
        mask[list(atoms)] = 1
        all_masks.append(mask)

    return torch.stack(all_masks, dim=1)
