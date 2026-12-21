import torch
from rdkit import Chem

from ames import settings

DETECTION_QUERIES = tuple(
    Chem.MolFromSmarts(smarts) for smarts in settings.SMARTS.values()
)
CORE_QUERIES = tuple(
    Chem.MolFromSmarts(smarts) for smarts in settings.CORE_SMARTS.values()
)
# Backward-compatible name for callers that inspect the extended queries.
QUERIES = DETECTION_QUERIES

for kind, queries in (
    ("extended", DETECTION_QUERIES),
    ("core", CORE_QUERIES),
):
    if any(query is None for query in queries):
        invalid = [
            name
            for name, query in zip(settings.SMARTS_NAMES, queries, strict=True)
            if query is None
        ]
        raise ValueError(f"invalid {kind} SMARTS patterns: {invalid}")


def compute_masks(mol: Chem.Mol) -> torch.Tensor:
    """Return ordered heavy-atom core masks gated by the extended SMARTS.

    The dataset labels were generated after adding explicit hydrogens and
    applying the extended SMARTS. Core SMARTS then define the chemically
    meaningful heavy atoms used by explanation evaluation. Hydrogens are
    temporary matching context and never enter the returned mask.
    """
    if not isinstance(mol, Chem.Mol):
        raise TypeError("mol must be an RDKit molecule")

    num_atoms = mol.GetNumAtoms()
    matching_mol = Chem.AddHs(mol)
    all_masks = []
    for detection_query, core_query in zip(
        DETECTION_QUERIES, CORE_QUERIES, strict=True
    ):
        mask = torch.zeros(num_atoms, dtype=torch.int)
        detection_matches = matching_mol.GetSubstructMatches(
            detection_query, uniquify=True, useChirality=False
        )
        detection_atoms = [set(match) for match in detection_matches]
        core_matches = matching_mol.GetSubstructMatches(
            core_query, uniquify=True, useChirality=False
        )
        atoms = {
            atom
            for core_match in core_matches
            if any(set(core_match) & detected for detected in detection_atoms)
            for atom in core_match
            if atom < num_atoms
        }
        if atoms:
            mask[list(atoms)] = 1
        all_masks.append(mask)

    return torch.stack(all_masks, dim=1)
