from pathlib import Path

from torch_geometric.data import Batch

from ames import settings
from ames.modules.model import Model


def load_latest_checkpoint(log_dir: str | Path = settings.LOG_DIR) -> Model:
    """Load the most recently modified training checkpoint for exploration."""
    root = Path(log_dir) / "train" / "runs"
    checkpoints = list(root.glob("*/checkpoints/epoch*.ckpt"))
    if not checkpoints:
        raise FileNotFoundError(f"no training checkpoints found under {root}")
    checkpoint = max(checkpoints, key=lambda path: path.stat().st_mtime)
    return Model.load_from_checkpoint(checkpoint, weights_only=False)


def batch_graph(dataset, index: int = 0) -> Batch:
    """Wrap one dataset graph in a PyG batch for qualitative analysis."""
    return Batch.from_data_list([dataset[index]])
