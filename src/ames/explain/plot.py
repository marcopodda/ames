from itertools import chain
import datamol as dm

from rdkit.Chem import Draw
from rdkit.Chem.Draw import rdMolDraw2D

import matplotlib.pyplot as plt
from matplotlib.patches import Patch


from ames.datamodule.utils import SMARTS
from ames.explain.utils import vec2text, svg_to_rgba_resvg


PALETTE = {
    0: (0.1215686275, 0.4666666667, 0.7058823529, 0.6),  # blue
    1: (1.0000000000, 0.4980392157, 0.0549019608, 0.6),  # orange
    2: (0.1725490196, 0.6274509804, 0.1725490196, 0.6),  # green
    3: (0.8392156863, 0.1529411765, 0.1568627451, 0.6),  # red
    4: (0.5803921569, 0.4039215686, 0.7411764706, 0.6),  # purple
    5: (0.5490196078, 0.3372549020, 0.2941176471, 0.6),  # brown
    6: (0.8901960784, 0.4666666667, 0.7607843137, 0.6),  # pink
    7: (0.4980392157, 0.4980392157, 0.4980392157, 0.6),  # gray
    8: (0.7372549020, 0.7411764706, 0.1333333333, 0.6),  # olive
    9: (0.0901960784, 0.7450980392, 0.8117647059, 0.6),  # cyan
}


def get_matching_atoms(mol, query):
    query_smarts = dm.from_smarts(query)
    matches = mol.GetSubstructMatches(query_smarts, uniquify=False, useChirality=False)
    matches = set(chain.from_iterable(matches))
    return list(matches)


def plot_molecule(mol, atoms):
    drawer = rdMolDraw2D.MolDraw2DSVG(400, 200)
    drawer.DrawMolecule(mol, highlightAtoms=atoms)
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    return svg


def plot_legend():
    labels = list(SMARTS.keys())
    palette = list(PALETTE.values())
    handles = [Patch(facecolor=c, edgecolor="none", label=lab) for c, lab in zip(palette, labels)]
    return handles


def highlight_atoms(mol, importances):
    values, indices = importances.max(1)
    values = values.clip(0)
    values = values / (values.max() + 1e-8)
    scaled = values.min() + (values**0.5) * (values.max() - values.min())

    num_atoms = importances.size(0)
    atom_list = list(range(num_atoms))
    atom_colors = {i: PALETTE[idx.item()] for i, idx in enumerate(indices)}
    atom_radii = {i: scaled[i].item() * 0.75 for i in atom_list}

    d2d = Draw.MolDraw2DSVG(600, 400)
    dopts = d2d.drawOptions()
    dopts.useBWAtomPalette()
    # we need to set the highlights to be circles or we'll end up with ovals
    # that fit around the atomic symbol
    dopts.atomHighlightsAreCircles = True

    # we need to provide highlightBonds=[] here to avoid having the bonds between highlighted atoms highlighted:
    d2d.DrawMolecule(
        mol,
        highlightAtoms=atom_list,
        highlightAtomColors=atom_colors,
        highlightAtomRadii=atom_radii,
        highlightBonds=[],
    )
    d2d.FinishDrawing()
    svg = d2d.GetDrawingText()
    return svg


def plot_highlighted_molecule(results):
    mol = dm.to_mol(results["smiles"])
    svg = highlight_atoms(mol, results["imp"])
    molimg = svg_to_rgba_resvg(svg)
    title = f"{results['smiles']} "
    title += f"(index:{results['index']})\n"
    title += f"target={vec2text(results['true'])}\n"
    title += f"predicted={vec2text(results['pred'])}"

    fig, axs = plt.subplots(1, 2, figsize=(8, 4))
    fig.suptitle(title)
    axs[0].imshow(molimg)
    axs[0].axis("off")
    axs[0].set_facecolor("white")

    axs[1].legend(
        handles=plot_legend(),
        loc="center",  # center inside ax1
        frameon=False,  # standalone look
        ncol=1,  # set >1 to make it multi-column
        handlelength=1.2,
        handleheight=1.2,
        labelspacing=0.6,
        borderpad=0.0,
    )
    axs[1].axis("off")

    fig.patch.set_facecolor("white")

    plt.tight_layout()
    plt.show()
