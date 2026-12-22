"""Hydra entry point for the paper's analyses on one trained checkpoint.

Runs, with no retraining, the analyses of the methodology review on top of an
``ames-analyze`` run (CAM) and an ``ames-attribute`` run (post-hoc methods) of
the same checkpoint:

1. Molecule-level bootstrap 95% intervals for every number.
2. Atom-type prior (training frequency of the atom type inside the core) and
   terminal-degree (1 / (1 + degree)) baselines next to CAM and the post-hoc
   methods, scored by the same code.
3. Halide strata (top-1 atom location, aryl/alkyl, element) and attribution
   mass by hop distance from the core (Figure 4).
4. Mask sensitivity: core, core dilated by one bond, and full detection match.
5. Fidelity (sufficiency, comprehensiveness) on halide, ester and amide, plus
   zeroing the halogen against zeroing its carbon.

Metrics come from gxai-eval (hit@1, hit@3, top-k@3, clipped and absolute mass,
expected ties) plus atom ROC-AUC, so they match the SMILES-model benchmark.
Every output lands in the Hydra run directory, with ``report.md`` on top.
"""

import time
from collections import defaultdict
from pathlib import Path

import hydra
import matplotlib
import numpy as np
import pandas as pd
import torch
from gxai_eval import evaluate
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from rdkit import Chem
from sklearn.metrics import roc_auc_score

from ames import settings
from ames.datamodule.dataset import MolDataset
from ames.datamodule.masks import DETECTION_QUERIES
from ames.explain.metrics import fidelity_metrics
from ames.explain.posthoc import NodeFeatureForward
from ames.modules.model import Model
from ames.utils import RankedLogger, configure_runtime, task_wrapper
from ames.utils.provenance import run_identity, sha256, write_json

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

log = RankedLogger(__name__, rank_zero_only=True)

GROUPS = list(settings.SMARTS_NAMES)
HALOGENS = {"F", "Cl", "Br", "I"}
NAMES = {
    ("hit", 1): "hit@1",
    ("hit", 3): "hit@3",
    ("topk", 1): "topk@1",
    ("topk", 3): "topk@3",
    ("mass", None): "mass_clip",
}
HEADLINE = ["hit@1", "topk@3", "mass_clip", "auroc"]


# ----------------------------------------------------------------------------- inputs


def atom_type(atom: Chem.Atom) -> tuple:
    return (
        atom.GetSymbol(),
        atom.GetIsAromatic(),
        atom.GetDegree(),
        atom.GetTotalNumHs(),
        atom.GetFormalCharge(),
    )


def type_prior(train: MolDataset) -> list[dict[tuple, float]]:
    """Per class, the training frequency with which an atom of each type lies in the core.

    Counted over atoms of training molecules that carry the class. Types never
    seen in such molecules score 0.
    """
    inside = [defaultdict(int) for _ in GROUPS]
    total = [defaultdict(int) for _ in GROUPS]
    for graph in train:
        mol = Chem.MolFromSmiles(graph.smiles)
        types = [atom_type(atom) for atom in mol.GetAtoms()]
        for c in range(len(GROUPS)):
            if graph.y[0, c] != 1:
                continue
            for index, kind in enumerate(types):
                total[c][kind] += 1
                inside[c][kind] += int(graph.mask[index, c])
    return [
        {kind: inside[c][kind] / count for kind, count in total[c].items()}
        for c in range(len(GROUPS))
    ]


def detection_mask(mol: Chem.Mol, c: int) -> np.ndarray:
    """Heavy atoms of every full detection match, as in the SMILES benchmark."""
    n = mol.GetNumAtoms()
    mask = np.zeros(n, dtype=np.int8)
    for match in Chem.AddHs(mol).GetSubstructMatches(
        DETECTION_QUERIES[c], uniquify=True, useChirality=False
    ):
        mask[[atom for atom in match if atom < n]] = 1
    return mask


def load_inputs(cfg: DictConfig):
    analysis_dir, attribution_dir = Path(cfg.analysis_dir), Path(cfg.attribution_dir)
    with np.load(analysis_dir / "cam_values.npz", allow_pickle=False) as archive:
        cam = {name: archive[name].copy() for name in archive.files}
    predictions = pd.read_parquet(analysis_dir / "predictions.parquet").sort_values(
        "molecule_index", ignore_index=True
    )
    with np.load(attribution_dir / "attributions.npz", allow_pickle=False) as archive:
        attributions = {name: archive[name].copy() for name in archive.files}
    if not np.array_equal(attributions["offsets"], cam["offsets"]):
        raise ValueError(
            f"{attribution_dir} and {analysis_dir} cover different molecules"
        )
    if (
        list(cam["class_names"]) != GROUPS
        or list(attributions["class_names"]) != GROUPS
    ):
        raise ValueError("class order differs from settings.SMARTS_NAMES")
    methods = {
        str(method): attributions[f"values_{method}"]
        for method in attributions["methods"]
    }
    return cam, predictions, methods


def build_pairs(cam, predictions, methods, prior) -> list[dict]:
    """One entry per (molecule, positive label) with masks, scores and atom context."""
    offsets, targets = (
        cam["offsets"],
        predictions[[f"target_{g}" for g in GROUPS]].to_numpy(),
    )
    pairs = []
    for m, smiles in enumerate(predictions["smiles"]):
        start, stop = int(offsets[m]), int(offsets[m + 1])
        mol = Chem.MolFromSmiles(smiles)
        if mol.GetNumAtoms() != stop - start:
            raise ValueError(f"atom count mismatch for molecule {m}")
        distances = Chem.GetDistanceMatrix(mol)
        types = [atom_type(atom) for atom in mol.GetAtoms()]
        degree = np.array([atom.GetDegree() for atom in mol.GetAtoms()], dtype=float)
        for c, group in enumerate(GROUPS):
            if targets[m, c] != 1:
                continue
            core = cam["masks"][start:stop, c].astype(np.int8)
            if not core.any():
                raise ValueError(
                    f"empty core mask for molecule {m}, {group}: stale analysis run?"
                )
            hops = distances[:, core.astype(bool)].min(axis=1)
            scores = {"cam": cam["values"][start:stop, c].astype(float)}
            for method, values in methods.items():
                scores[method] = values[start:stop, c].astype(float)
            scores["prior"] = np.array([prior[c].get(kind, 0.0) for kind in types])
            # Terminal atoms first: a positive, decreasing function of degree, so mass is defined too.
            scores["degree"] = 1.0 / (1.0 + degree)
            pairs.append(
                {
                    "molecule": m,
                    "group": group,
                    "c": c,
                    "mol": mol,
                    "masks": {
                        "core": core,
                        "dilated": (hops <= 1).astype(np.int8),
                        "detection": detection_mask(mol, c) | core,
                    },
                    "hops": hops,
                    "scores": scores,
                }
            )
    return pairs


# ----------------------------------------------------------------------------- scoring


def score_pairs(pairs: list[dict]) -> pd.DataFrame:
    """Long table: masks, method, group, molecule, name, value, random."""
    frames = []
    for masks in ("core", "dilated", "detection"):
        records = [
            {
                "molecule": p["molecule"],
                "group": p["group"],
                "method": method,
                "scores": s,
                "mask": p["masks"][masks],
            }
            for p in pairs
            for method, s in p["scores"].items()
        ]
        clip = evaluate(records, ks=(1, 3), ties="expected", negatives="clip")
        absolute = evaluate(records, ks=(1,), metrics=("mass",), negatives="abs")
        clip["name"] = [
            NAMES[(metric, None if pd.isna(k) else int(k))]
            for metric, k in zip(clip["metric"], clip["k"])
        ]
        absolute["name"] = "mass_abs"
        auroc = pd.DataFrame(
            [
                {
                    "molecule": r["molecule"],
                    "group": r["group"],
                    "method": r["method"],
                    "name": "auroc",
                    "value": roc_auc_score(r["mask"], r["scores"])
                    if 0 < r["mask"].sum() < r["mask"].size
                    else np.nan,
                    "random": 0.5,
                }
                for r in records
            ]
        )
        columns = ["molecule", "group", "method", "name", "value", "random"]
        frame = pd.concat([clip[columns], absolute[columns], auroc], ignore_index=True)
        frames.append(frame.assign(masks=masks))
    table = pd.concat(frames, ignore_index=True)
    return table[table["value"].notna()]


class Bootstrap:
    """Molecule resampling weights shared by every estimate, so differences are paired."""

    def __init__(self, n_molecules: int, resamples: int, seed: int):
        draws = np.random.default_rng(seed).integers(
            0, n_molecules, size=(resamples, n_molecules)
        )
        self.weights = np.zeros((resamples, n_molecules))
        np.add.at(self.weights, (np.arange(resamples)[:, None], draws), 1.0)
        self.n = n_molecules

    def samples(self, molecules: np.ndarray, values: np.ndarray) -> np.ndarray:
        total = np.bincount(molecules, weights=values, minlength=self.n)
        count = np.bincount(molecules, minlength=self.n).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (self.weights @ total) / (self.weights @ count)


def ci(samples: np.ndarray) -> tuple[float, float]:
    finite = samples[np.isfinite(samples)]
    return (
        tuple(np.percentile(finite, [2.5, 97.5])) if finite.size else (np.nan, np.nan)
    )


def summarize(
    table: pd.DataFrame, boot: Bootstrap, keys: list[str], value: str = "value"
) -> pd.DataFrame:
    rows = []
    for key, frame in table.groupby(keys, sort=True):
        low, high = ci(
            boot.samples(
                frame["molecule"].to_numpy(), frame[value].to_numpy(dtype=float)
            )
        )
        mean = float(frame[value].mean())
        row = {
            **dict(zip(keys, key if isinstance(key, tuple) else (key,))),
            "n": len(frame),
            "mean": mean,
        }
        row.update(ci_low=low, ci_high=high)
        if "random" in frame:
            chance = float(frame["random"].mean())
            row["random"] = chance
            row["chance_corrected"] = (
                (mean - chance) / (1 - chance) if chance < 1 else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def versus(
    table: pd.DataFrame, boot: Bootstrap, keys: list[str], reference: str = "cam"
) -> pd.DataFrame:
    """Each method minus the reference method, paired on molecule/label pairs."""
    rows = []
    for key, frame in table.groupby(keys, sort=True):
        wide = frame.pivot_table(
            index=["molecule", "group"], columns="method", values="value"
        )
        if reference not in wide:
            continue
        for method in wide.columns.drop(reference):
            both = wide[[reference, method]].dropna()
            difference = (both[method] - both[reference]).to_numpy()
            molecules = both.index.get_level_values("molecule").to_numpy()
            low, high = ci(boot.samples(molecules, difference))
            rows.append(
                {
                    **dict(zip(keys, key)),
                    "method": method,
                    "minus": reference,
                    "difference": float(difference.mean()),
                    "ci_low": low,
                    "ci_high": high,
                    "excludes_zero": bool(low > 0 or high < 0),
                }
            )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- halide and distance


def halide_strata(pairs: list[dict], table: pd.DataFrame, boot: Bootstrap):
    rows, locations = [], []
    for p in pairs:
        if p["group"] != "halide":
            continue
        core = p["masks"]["core"].astype(bool)
        carbons = [
            atom.GetNeighbors()[0]
            for atom in p["mol"].GetAtoms()
            if atom.GetSymbol() in HALOGENS and atom.GetDegree() == 1
        ]
        aromatic = {carbon.GetIsAromatic() for carbon in carbons}
        context = (
            "aryl"
            if aromatic == {True}
            else "alkyl"
            if aromatic == {False}
            else "mixed"
        )
        elements = {
            atom.GetSymbol()
            for atom in p["mol"].GetAtoms()
            if atom.GetSymbol() in HALOGENS
        }
        element = next(iter(elements)) if len(elements) == 1 else "mixed"
        size = "k=1" if core.sum() == 1 else "k>1"
        rows.append(
            {
                "molecule": p["molecule"],
                "context": context,
                "element": element,
                "core_size": size,
            }
        )
        for method, scores in p["scores"].items():
            top = int(np.argsort(-scores, kind="stable")[0])
            hop = p["hops"][top]
            where = (
                "core"
                if hop == 0
                else "first neighbour"
                if hop == 1
                else "two or more bonds"
            )
            locations.append(
                {
                    "molecule": p["molecule"],
                    "method": method,
                    "location": where,
                    "context": context,
                }
            )
    strata = pd.DataFrame(rows).drop_duplicates("molecule")
    hits = table[
        (table["masks"] == "core")
        & (table["group"] == "halide")
        & (table["name"] == "hit@1")
    ]
    hits = hits.merge(strata, on="molecule")
    by_stratum = pd.concat(
        [
            summarize(hits, boot, [column, "method"])
            .rename(columns={column: "level"})
            .assign(stratum=column)
            for column in ("context", "element", "core_size")
        ],
        ignore_index=True,
    )
    location = pd.DataFrame(locations)
    shares = []
    for (method, context), frame in pd.concat(
        [location, location.assign(context="all")]
    ).groupby(["method", "context"]):
        for where in ("core", "first neighbour", "two or more bonds"):
            indicator = (frame["location"] == where).astype(float)
            low, high = ci(
                boot.samples(frame["molecule"].to_numpy(), indicator.to_numpy())
            )
            shares.append(
                {
                    "method": method,
                    "context": context,
                    "location": where,
                    "n": len(frame),
                    "share": indicator.mean(),
                    "ci_low": low,
                    "ci_high": high,
                }
            )
    return by_stratum, pd.DataFrame(shares)


def mass_by_distance(pairs: list[dict], boot: Bootstrap) -> pd.DataFrame:
    rows = []
    for p in pairs:
        for method, scores in p["scores"].items():
            positive = np.clip(scores, 0.0, None)
            total = positive.sum()
            if total == 0:
                continue
            for label, selector in (
                ("0", p["hops"] == 0),
                ("1", p["hops"] == 1),
                ("2+", p["hops"] >= 2),
            ):
                rows.append(
                    {
                        "molecule": p["molecule"],
                        "group": p["group"],
                        "method": method,
                        "hops": label,
                        "share": positive[selector].sum() / total,
                    }
                )
    table = pd.DataFrame(rows)
    return summarize(table, boot, ["method", "group", "hops"], value="share")


def plot_mass_by_distance(table: pd.DataFrame, methods: list[str], path: Path) -> None:
    fig, axes = plt.subplots(
        1, len(methods), figsize=(4.2 * len(methods), 4.2), sharey=True, squeeze=False
    )
    colours = {"0": "#2f6f9f", "1": "#8fb8d8", "2+": "#d9d9d9"}
    for axis, method in zip(axes[0], methods):
        part = (
            table[table["method"] == method]
            .pivot(index="group", columns="hops", values="mean")
            .reindex(GROUPS)
        )
        left = np.zeros(len(part))
        for hops in ("0", "1", "2+"):
            axis.barh(
                part.index,
                part[hops],
                left=left,
                color=colours[hops],
                label={"0": "core", "1": "1 bond", "2+": "2+ bonds"}[hops],
            )
            left += part[hops].to_numpy()
        axis.set_title(method)
        axis.set_xlim(0, 1)
        axis.set_xlabel("share of positive attribution")
        axis.invert_yaxis()
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------- fidelity


@torch.no_grad()
def fidelity(pairs, dataset, model, classes, methods, device) -> pd.DataFrame:
    """Probabilities after zeroing atom features: keep only S, or remove S.

    S is the top-k atoms of a method (k = core size, stable order) or the core
    itself. For halides, also zero only the halogens or only their carbons.
    """
    mpnet = model.mpnet.to(device).eval()
    rows = []
    for p in pairs:
        if p["group"] not in classes:
            continue
        graph = dataset[p["molecule"]].to(device)
        forward = NodeFeatureForward(mpnet, graph.edge_index, graph.edge_attr)
        core = p["masks"]["core"].astype(bool)
        k = int(core.sum())
        sets = {"reference (core)": core}
        for method in methods:
            selected = np.zeros(core.size, dtype=bool)
            selected[np.argsort(-p["scores"][method], kind="stable")[:k]] = True
            sets[method] = selected
        variants, labels = [graph.x], [("original", None)]
        for name, selected in sets.items():
            keep = torch.as_tensor(selected, device=device)
            variants += [graph.x * keep.unsqueeze(1), graph.x * (~keep).unsqueeze(1)]
            labels += [("explanation", name), ("complement", name)]
        if p["group"] == "halide":
            halogens = np.array(
                [atom.GetSymbol() in HALOGENS for atom in p["mol"].GetAtoms()]
            )
            carbons = np.zeros(core.size, dtype=bool)
            for atom in p["mol"].GetAtoms():
                if atom.GetSymbol() in HALOGENS:
                    carbons[
                        [neighbour.GetIdx() for neighbour in atom.GetNeighbors()]
                    ] = True
            for name, selected in (
                ("zero halogens", halogens),
                ("zero carbons bearing halogens", carbons),
            ):
                variants.append(
                    graph.x * (~torch.as_tensor(selected, device=device)).unsqueeze(1)
                )
                labels.append(("halide", name))
        probabilities = (
            torch.sigmoid(forward(torch.stack(variants))[:, p["c"]]).cpu().numpy()
        )
        row = {
            "molecule": p["molecule"],
            "group": p["group"],
            "original": probabilities[0],
        }
        for (kind, name), probability in zip(labels[1:], probabilities[1:]):
            row[f"{kind}|{name}"] = probability
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_fidelity(
    table: pd.DataFrame, methods: list[str], boot: Bootstrap
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for group, frame in table.groupby("group"):
        for name in ["reference (core)", *methods]:
            scores = fidelity_metrics(
                frame["original"],
                frame[f"explanation|{name}"],
                frame[f"complement|{name}"],
            )
            row = {"group": group, "set": name, "n": len(frame), **scores}
            for part, column in (
                ("sufficiency", "explanation"),
                ("comprehensiveness", "complement"),
            ):
                drop = (frame["original"] - frame[f"{column}|{name}"]).to_numpy()
                row[f"{part}_ci_low"], row[f"{part}_ci_high"] = ci(
                    boot.samples(frame["molecule"].to_numpy(), drop)
                )
            rows.append(row)
    halide = table[table["group"] == "halide"]
    contrast = []
    for name in ("zero halogens", "zero carbons bearing halogens"):
        drop = (halide["original"] - halide[f"halide|{name}"]).to_numpy()
        low, high = ci(boot.samples(halide["molecule"].to_numpy(), drop))
        contrast.append(
            {
                "perturbation": name,
                "n": len(halide),
                "mean_probability_drop": drop.mean(),
                "ci_low": low,
                "ci_high": high,
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(contrast)


# ----------------------------------------------------------------------------- report


def fmt(frame: pd.DataFrame, columns: list[str]) -> str:
    shown = frame[columns].copy()
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in shown.itertuples(index=False):
        lines.append(
            "| "
            + " | ".join(
                f"{value:.3f}" if isinstance(value, float) else str(value)
                for value in row
            )
            + " |"
        )
    return "\n".join(lines)


def with_ci(
    frame: pd.DataFrame, value: str = "mean", low: str = "ci_low", high: str = "ci_high"
) -> pd.Series:
    return [
        f"{v:.3f} [{lo:.3f}, {hi:.3f}]"
        for v, lo, hi in zip(frame[value], frame[low], frame[high])
    ]


def write_report(
    out: Path,
    overall,
    per_class,
    cam_vs,
    strata,
    locations,
    distance,
    fid,
    contrast,
    stability,
) -> None:
    lines = [
        "# Paper analysis",
        "",
        "Values: mean [95% bootstrap interval over molecules]. Positive molecule/label pairs of the test split.",
        "",
    ]

    wide = overall[
        (overall["masks"] == "core") & overall["name"].isin(HEADLINE)
    ].assign(cell=lambda f: with_ci(f))
    table = wide.pivot(index="method", columns="name", values="cell")[
        HEADLINE
    ].reset_index()
    random = overall[
        (overall["masks"] == "core") & (overall["method"] == "cam")
    ].set_index("name")["random"]
    lines += [
        "## 1-2. Methods and baselines, core masks",
        "",
        fmt(table, ["method", *HEADLINE]),
        "",
    ]
    lines += [
        "Random: "
        + ", ".join(
            f"{name} {random[name]:.3f}" for name in HEADLINE if name in random
        ),
        "",
    ]

    hit = per_class[(per_class["masks"] == "core") & (per_class["name"] == "hit@1")]
    grid = (
        hit.pivot(index="group", columns="method", values="mean")
        .reindex(GROUPS)
        .reset_index()
    )
    lines += [
        "## 2. hit@1 per class, core masks",
        "",
        fmt(grid, list(grid.columns)),
        "",
    ]

    gaps = cam_vs[
        (cam_vs["masks"] == "core")
        & cam_vs["name"].isin(["hit@1", "topk@3", "mass_clip"])
    ].copy()
    gaps["cell"] = with_ci(gaps, "difference")
    gaps = gaps.pivot(index="method", columns="name", values="cell").reset_index()
    lines += [
        "## 1. Each method minus CAM, core masks (paired)",
        "",
        fmt(gaps, list(gaps.columns)),
        "",
    ]

    location = locations[locations["context"] == "all"].copy()
    location["cell"] = with_ci(location, "share")
    location = location.pivot(
        index="method", columns="location", values="cell"
    ).reset_index()
    lines += [
        "## 3. Halide: where the top atom lies",
        "",
        fmt(location, list(location.columns)),
        "",
    ]
    part = strata[strata["method"].isin(["cam", "ig", "occlusion", "prior"])].copy()
    part["cell"] = with_ci(part)
    part = part.pivot(
        index=["stratum", "level"], columns="method", values="cell"
    ).reset_index()
    counts = strata[strata["method"] == "cam"].set_index(["stratum", "level"])["n"]
    part.insert(
        2, "n", [int(counts[(s, lv)]) for s, lv in zip(part["stratum"], part["level"])]
    )
    lines += [
        "## 3. Halide hit@1 by stratum, core masks",
        "",
        fmt(part, list(part.columns)),
        "",
    ]

    cam_distance = (
        distance[distance["method"] == "cam"]
        .pivot(index="group", columns="hops", values="mean")
        .reindex(GROUPS)
        .reset_index()
    )
    lines += [
        "## 3. CAM positive mass by distance from the core (Figure 4: `mass_by_distance.png`)",
        "",
        fmt(cam_distance, ["group", "0", "1", "2+"]),
        "",
    ]

    lines += ["## 4. Mask sensitivity", ""]
    sens = overall[
        overall["name"].isin(["hit@1", "topk@3"])
        & overall["method"].isin(["cam", "ig", "occlusion", "prior"])
    ].copy()
    sens["cell"] = with_ci(sens)
    sens = sens.pivot(index=["name", "method"], columns="masks", values="cell")[
        ["core", "dilated", "detection"]
    ].reset_index()
    lines += [
        fmt(sens, list(sens.columns)),
        "",
        "Spearman correlation of per-class CAM hit@1 between mask sets:",
        "",
        fmt(stability, list(stability.columns)),
        "",
    ]

    fid = fid.copy()
    fid["sufficiency (lower better)"] = with_ci(
        fid, "sufficiency", "sufficiency_ci_low", "sufficiency_ci_high"
    )
    fid["comprehensiveness (higher better)"] = with_ci(
        fid,
        "comprehensiveness",
        "comprehensiveness_ci_low",
        "comprehensiveness_ci_high",
    )
    lines += [
        "## 5. Fidelity (zeroed atom features, k = core size)",
        "",
        fmt(
            fid,
            [
                "group",
                "set",
                "n",
                "sufficiency (lower better)",
                "comprehensiveness (higher better)",
                "fidelity",
            ],
        ),
        "",
    ]
    contrast = contrast.copy()
    contrast["drop"] = with_ci(contrast, "mean_probability_drop")
    lines += [
        "## 5. Halide: zero the halogen or its carbon",
        "",
        fmt(contrast, ["perturbation", "n", "drop"]),
        "",
    ]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------------------- entry point


@task_wrapper
def paper_analysis(cfg: DictConfig) -> dict:
    started = time.perf_counter()
    checkpoint = Path(cfg.ckpt_path).expanduser().resolve()
    out = Path(HydraConfig.get().runtime.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    data_root = Path(cfg.paths.data_dir) / "ames"

    cam, predictions, methods = load_inputs(cfg)
    log.info("Building the atom-type prior from the training split")
    prior = type_prior(MolDataset("train", root=data_root))
    pairs = build_pairs(cam, predictions, methods, prior)
    boot = Bootstrap(len(predictions), cfg.resamples, cfg.bootstrap_seed)
    log.info(
        f"{len(pairs)} molecule/label pairs; scoring {len(pairs[0]['scores'])} methods on three mask sets"
    )

    table = score_pairs(pairs)
    overall = summarize(table, boot, ["masks", "name", "method"])
    per_class = summarize(table, boot, ["masks", "name", "group", "method"])
    cam_vs = versus(table, boot, ["masks", "name"])
    strata, locations = halide_strata(pairs, table, boot)
    distance = mass_by_distance(pairs, boot)
    plot_mass_by_distance(
        distance, list(cfg.distance_figure_methods), out / "mass_by_distance.png"
    )

    hit = per_class[
        (per_class["name"] == "hit@1") & (per_class["method"] == "cam")
    ].pivot(index="group", columns="masks", values="mean")
    stability = (
        hit.corr(method="spearman")
        .round(3)
        .reset_index()
        .rename(columns={"masks": "masks"})
    )

    log.info("Fidelity on " + ", ".join(cfg.fidelity_classes))
    model = Model.load_from_checkpoint(
        checkpoint, weights_only=False, map_location=cfg.device
    )
    fid_pairs = fidelity(
        pairs,
        MolDataset(cfg.partition, root=data_root),
        model,
        set(cfg.fidelity_classes),
        list(cfg.fidelity_methods),
        cfg.device,
    )
    fid, contrast = summarize_fidelity(fid_pairs, list(cfg.fidelity_methods), boot)

    for name, frame in {
        "per_pair_scores": table,
        "overall": overall,
        "per_class": per_class,
        "methods_minus_cam": cam_vs,
        "halide_strata": strata,
        "halide_top_atom_location": locations,
        "mass_by_distance": distance,
        "mask_stability": stability,
        "fidelity_per_pair": fid_pairs,
        "fidelity": fid,
        "halide_zeroing": contrast,
    }.items():
        frame.round(6).to_csv(
            out / f"{name}.csv.gz"
            if name in {"per_pair_scores"}
            else out / f"{name}.csv",
            index=False,
        )
    write_report(
        out,
        overall,
        per_class,
        cam_vs,
        strata,
        locations,
        distance,
        fid,
        contrast,
        stability,
    )
    write_json(
        out / "provenance.json",
        {
            **run_identity(cfg, data_dir=data_root),
            "checkpoint": {"path": checkpoint, "sha256": sha256(checkpoint)},
            "inputs": {
                "analysis_dir": Path(cfg.analysis_dir).resolve(),
                "cam_values_sha256": sha256(Path(cfg.analysis_dir) / "cam_values.npz"),
                "attribution_dir": Path(cfg.attribution_dir).resolve(),
                "attributions_sha256": sha256(
                    Path(cfg.attribution_dir) / "attributions.npz"
                ),
            },
            "pairs": len(pairs),
            "seconds": time.perf_counter() - started,
        },
    )
    log.info(f"Report: {out / 'report.md'}")
    return {"pairs": len(pairs)}


@hydra.main(
    version_base="1.3",
    config_path=settings.CONFIG_DIR.as_posix(),
    config_name="paper_analysis.yaml",
)
def main(cfg: DictConfig) -> None:
    """Run the paper analyses from the command line."""
    configure_runtime(cfg)
    paper_analysis(cfg)


if __name__ == "__main__":
    main()
