"""Load persisted analysis runs for notebooks and downstream inspection."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ames import settings
from ames.explain.metrics import plausibility_metrics

REQUIRED_ARTIFACTS = (
    "overview.json",
    "per_class.csv",
    "predictions.parquet",
    "explanation_metrics.csv",
    "errors.csv",
    "cam_values.npz",
    "provenance.json",
)


@dataclass(frozen=True)
class AnalysisRun:
    """In-memory view of one completed ``ames-analyze`` run."""

    path: Path
    overview: dict
    per_class: pd.DataFrame
    predictions: pd.DataFrame
    explanation_metrics: pd.DataFrame
    errors: pd.DataFrame
    cam: dict[str, np.ndarray]
    provenance: dict

    @property
    def partition(self) -> str:
        return self.provenance["dataset"]["partition"]

    def molecule(self, index: int):
        """Return visualization inputs and metrics for one dataset row."""
        if not 0 <= index < len(self.predictions):
            raise IndexError(f"molecule index must be between 0 and {len(self.predictions) - 1}")
        row = self.predictions.iloc[index]
        if int(row["molecule_index"]) != index:
            raise ValueError("prediction rows are not aligned with CAM molecule offsets")

        start, stop = self.cam["offsets"][index : index + 2]
        importances = torch.from_numpy(self.cam["values"][start:stop].copy())
        ground_truth = torch.from_numpy(self.cam["masks"][start:stop].copy())
        results = {
            "index": index,
            "smiles": row["smiles"],
            "true": [int(row[f"target_{name}"]) for name in settings.SMARTS_NAMES],
            "pred": [int(row[f"prediction_{name}"]) for name in settings.SMARTS_NAMES],
            "logits": torch.tensor(
                [row[f"logit_{name}"] for name in settings.SMARTS_NAMES],
                dtype=torch.float32,
            ),
            "imp": importances,
            "bias": torch.from_numpy(self.cam["bias"].copy()),
        }
        return results, ground_truth, plausibility_metrics(ground_truth, importances)


def load_analysis_run(
    run: str | Path | None = None,
    *,
    log_dir: str | Path = settings.LOG_DIR,
) -> AnalysisRun:
    """Load an explicit analysis directory/name, or the latest completed run."""
    root = Path(log_dir) / "analyze" / "runs"
    if run is None:
        candidates = list_analysis_runs(log_dir=log_dir)
        if not candidates:
            raise FileNotFoundError(f"no complete analysis runs found under {root}")
        path = max(
            candidates,
            key=lambda item: ((item / "provenance.json").stat().st_mtime_ns, item.name),
        )
    else:
        supplied = Path(run).expanduser()
        path = supplied if supplied.is_dir() else root / supplied
        if not _is_complete(path):
            missing = [name for name in REQUIRED_ARTIFACTS if not (path / name).is_file()]
            raise FileNotFoundError(f"incomplete analysis run {path}; missing: {', '.join(missing)}")

    with np.load(path / "cam_values.npz", allow_pickle=False) as archive:
        cam = {name: archive[name].copy() for name in archive.files}
    if "masks" not in cam:
        raise ValueError(
            f"{path / 'cam_values.npz'} predates saved SMARTS masks; rerun ames-analyze"
        )
    return AnalysisRun(
        path=path.resolve(),
        overview=json.loads((path / "overview.json").read_text(encoding="utf-8")),
        per_class=pd.read_csv(path / "per_class.csv"),
        predictions=pd.read_parquet(path / "predictions.parquet"),
        explanation_metrics=pd.read_csv(path / "explanation_metrics.csv"),
        errors=pd.read_csv(path / "errors.csv"),
        cam=cam,
        provenance=json.loads((path / "provenance.json").read_text(encoding="utf-8")),
    )


def list_analysis_runs(*, log_dir: str | Path = settings.LOG_DIR) -> list[Path]:
    """Return complete analysis directories from oldest to newest provenance."""
    root = Path(log_dir) / "analyze" / "runs"
    candidates = [path for path in root.iterdir() if _is_complete(path)] if root.is_dir() else []
    return sorted(
        candidates,
        key=lambda item: ((item / "provenance.json").stat().st_mtime_ns, item.name),
    )


def _is_complete(path):
    return path.is_dir() and all((path / name).is_file() for name in REQUIRED_ARTIFACTS)
