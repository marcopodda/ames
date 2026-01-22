import os
import subprocess
import tempfile
from itertools import chain

import datamol as dm
import numpy as np
from PIL import Image
from torch_geometric.data import Batch

from ames import settings
from ames.datamodule.dataset import MolDataset
from ames.datamodule.utils import SMARTS
from ames.modules.model import Model


def get_matching_atoms(mol, query):
    if isinstance(mol, str):
        mol = dm.to_mol(mol)

    if isinstance(query, str):
        query = dm.from_smarts(query)

    matches = mol.GetSubstructMatches(query, uniquify=False, useChirality=False)  # type: ignore
    matches = set(chain.from_iterable(matches))
    return list(matches)


def load_latest_checkpoint():
    root = settings.LOG_DIR / "train" / "runs"
    folder = sorted(root.iterdir())[-1] / "checkpoints"
    ckpt_path = sorted(folder.glob("epoch*.ckpt"))[-1]
    return Model.load_from_checkpoint(ckpt_path, weights_only=False)


def load_batched_graph(partition="train", index=0):
    data = MolDataset(partition=partition)
    return Batch.from_data_list([data[index]])  # type: ignore


def vec2text(vec):
    names = list(SMARTS.keys())

    results = []
    for pos, i in enumerate(vec):
        if i == 1:
            results.append(names[pos])
    if results == []:
        return "none"
    return ", ".join(results)


def svg_to_rgba_resvg(svg_str: str) -> np.ndarray:
    with tempfile.TemporaryDirectory() as d:
        in_svg = os.path.join(d, "in.svg")
        out_png = os.path.join(d, "out.png")
        with open(in_svg, "w", encoding="utf-8") as f:
            f.write(svg_str)

        cmd = ["resvg", in_svg, out_png]
        cmd += ["-w", "600", "-h", "400", "--dpi", "300"]
        subprocess.run(cmd, check=True)

        im = Image.open(out_png).convert("RGBA")
        return np.asarray(im)
