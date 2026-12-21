"""Run identity: code version, data hashes, and software versions."""

import hashlib
import json
import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException

from ames import settings

PACKAGES = ("ames", "torch", "torch_geometric", "lightning", "rdkit", "numpy")


def sha256(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_state(root=settings.PROJECT_ROOT) -> dict:
    """Return the commit and whether tracked or untracked files differ from it."""

    def run(*args):
        result = subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True, check=False
        )
        return result.stdout.strip() if result.returncode == 0 else None

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain")
    return {"commit": commit, "dirty": None if status is None else bool(status)}


def raw_data_hashes(data_dir) -> dict:
    raw = Path(data_dir) / "raw"
    return {path.name: sha256(path) for path in sorted(raw.glob("*.csv"))}


def software_versions() -> dict:
    versions = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def run_identity(cfg=None, data_dir=None) -> dict:
    """Describe the code, raw data, seed, and software used by one run."""
    identity = {"git": git_state(), "software": software_versions()}
    if data_dir is not None:
        identity["raw_data_sha256"] = raw_data_hashes(data_dir)
    if cfg is not None:
        identity["seed"] = cfg.get("seed")
        try:
            identity["config"] = OmegaConf.to_container(cfg, resolve=True)
        except (OmegaConfBaseException, ValueError):  # ${hydra:...} needs a Hydra app
            identity["config"] = OmegaConf.to_container(cfg, resolve=False)
    return identity


def write_json(path, values) -> None:
    Path(path).write_text(
        json.dumps(json_ready(values), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def json_ready(value):
    if OmegaConf.is_config(value):
        return json_ready(OmegaConf.to_container(value, resolve=True))
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, torch.Tensor):
        return json_ready(value.detach().cpu().tolist())
    if isinstance(value, np.generic):
        return json_ready(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value
