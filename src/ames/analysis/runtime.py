import inspect
from pathlib import Path

import torch
from torch_geometric.data import Batch

from ames import settings
from ames.modules import model as model_module


def _require_current_model_api() -> None:
    """Fail clearly when a notebook kernel still holds pre-change AMES classes."""
    parameters = inspect.signature(model_module.MPNetwork.__init__).parameters
    if "self_contribution" not in parameters:
        raise RuntimeError(
            "The notebook kernel has a stale AMES model loaded. Restart the kernel "
            "and run all cells so MPNetwork includes the self_contribution option."
        )


def checkpoint_score(path: Path) -> float:
    """Read Lightning's recorded model-selection score from a checkpoint."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    scores = [
        state["best_model_score"]
        for state in checkpoint.get("callbacks", {}).values()
        if state.get("best_model_score") is not None
    ]
    if len(scores) != 1:
        raise ValueError(f"expected one model-selection score in {path}, found {len(scores)}")
    return float(scores[0])


def load_best_checkpoint(log_dir: str | Path = settings.LOG_DIR) -> model_module.Model:
    """Load the regular-run checkpoint with the highest validation score."""
    _require_current_model_api()
    root = Path(log_dir) / "train" / "runs"
    checkpoints = list(root.glob("*/checkpoints/epoch*.ckpt"))
    if not checkpoints:
        raise FileNotFoundError(f"no training checkpoints found under {root}")
    checkpoint = max(checkpoints, key=lambda path: (checkpoint_score(path), path.stat().st_mtime))
    model = model_module.Model.load_from_checkpoint(checkpoint, weights_only=False)
    model.analysis_checkpoint_path = checkpoint.resolve()  # ty: ignore
    return model


def batch_graph(dataset, index: int = 0) -> Batch:
    """Wrap one dataset graph in a PyG batch for qualitative analysis."""
    return Batch.from_data_list([dataset[index]])
