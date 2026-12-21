"""Hydra entry point for post-hoc GNN attributions on one dataset split.

Computes the methods in :mod:`ames.explain.posthoc` for every (molecule,
positive label) pair and writes them, packed like ``cam_values.npz``, to
``attributions.npz`` with a ``provenance.json`` beneath the Hydra output
directory. Pairs that are not computed hold ``nan``.
"""

import time
from pathlib import Path

import hydra
import numpy as np
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from ames import settings
from ames.datamodule.dataset import MolDataset, preprocessing_key
from ames.explain.posthoc import METHODS, attribute_graph
from ames.modules.model import Model
from ames.utils import RankedLogger, configure_runtime, task_wrapper
from ames.utils.provenance import run_identity, sha256, write_json

log = RankedLogger(__name__, rank_zero_only=True)


@task_wrapper
def attribute(cfg: DictConfig) -> dict:
    checkpoint = Path(cfg.ckpt_path).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    if cfg.partition not in MolDataset.PARTITIONS:
        raise ValueError(f"partition must be one of {sorted(MolDataset.PARTITIONS)}")
    if cfg.labels not in ("positive", "all"):
        raise ValueError("labels must be 'positive' or 'all'")
    methods = list(cfg.methods)
    unknown = sorted(set(methods) - set(METHODS))
    if unknown:
        raise ValueError(f"unknown methods {unknown}; choose from {METHODS}")

    torch.set_grad_enabled(True)
    model = Model.load_from_checkpoint(checkpoint, weights_only=False, map_location=cfg.device)
    mpnet = model.mpnet.to(cfg.device).eval()
    data_root = Path(cfg.paths.data_dir) / "ames"
    dataset = MolDataset(cfg.partition, root=data_root)
    count = len(dataset) if cfg.max_molecules is None else min(int(cfg.max_molecules), len(dataset))

    sizes = [dataset[m].num_nodes for m in range(count)]
    offsets = np.r_[0, np.cumsum(sizes)].astype(np.int64)
    values = {method: np.full((offsets[-1], settings.NUM_LABELS), np.nan) for method in methods}
    smiles, pair, started = [], 0, time.perf_counter()
    for m in range(count):
        graph = dataset[m].to(cfg.device)
        smiles.append(graph.smiles)
        target = graph.y[0].cpu().numpy()
        classes = [c for c in range(settings.NUM_LABELS) if cfg.labels == "all" or target[c] == 1]
        if not classes:
            continue
        scores = attribute_graph(
            mpnet,
            graph,
            classes,
            methods=methods,
            n_steps=cfg.n_steps,
            n_samples=cfg.n_samples,
            seed=cfg.seed + pair,
        )
        for method in methods:
            values[method][offsets[m] : offsets[m + 1], classes] = scores[method]
        pair += len(classes)
        if (m + 1) % 100 == 0:
            log.info(f"{m + 1}/{count} molecules, {pair} pairs, {time.perf_counter() - started:.0f}s")

    output_dir = Path(HydraConfig.get().runtime.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "attributions.npz",
        offsets=offsets,
        smiles=np.asarray(smiles),
        class_names=np.asarray(settings.SMARTS_NAMES),
        methods=np.asarray(methods),
        **{f"values_{method}": array for method, array in values.items()},
    )
    processed_path = Path(dataset.processed_paths[0]).resolve()
    provenance = {
        **run_identity(cfg, data_dir=data_root),
        "checkpoint": {"path": checkpoint, "sha256": sha256(checkpoint)},
        "dataset": {
            "partition": cfg.partition,
            "processed_path": processed_path,
            "sha256": sha256(processed_path),
            "preprocessing_key": preprocessing_key(),
            "molecules": count,
        },
        "attribution": {
            "methods": methods,
            "labels": cfg.labels,
            "pairs": pair,
            "n_steps": cfg.n_steps,
            "n_samples": cfg.n_samples,
            "seed": cfg.seed,
            "device": str(cfg.device),
            "class_order": settings.SMARTS_NAMES,
            "seconds": time.perf_counter() - started,
        },
        "model_hyperparameters": dict(model.hparams),
    }
    write_json(output_dir / "provenance.json", provenance)
    log.info(f"Wrote {pair} molecule/class pairs to {output_dir / 'attributions.npz'}")
    return provenance


@hydra.main(version_base="1.3", config_path=settings.CONFIG_DIR.as_posix(), config_name="attribute.yaml")
def main(cfg: DictConfig) -> None:
    """Compute post-hoc attributions from the command line."""
    configure_runtime(cfg)
    attribute(cfg)


if __name__ == "__main__":
    main()
