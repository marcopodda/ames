from unittest.mock import patch

import torch

from ames.analysis.runtime import checkpoint_score, load_best_checkpoint


def save_checkpoint(path, score):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"callbacks": {"checkpoint": {"best_model_score": torch.tensor(score)}}}, path)


def test_checkpoint_score_reads_lightning_model_selection_state(tmp_path):
    checkpoint = tmp_path / "epoch_001.ckpt"
    save_checkpoint(checkpoint, 0.75)

    assert checkpoint_score(checkpoint) == 0.75


@patch("ames.analysis.runtime.model_module.Model.load_from_checkpoint")
def test_best_checkpoint_is_selected_by_score_not_modification_time(load_model, tmp_path):
    older_better = tmp_path / "train" / "runs" / "old" / "checkpoints" / "epoch_001.ckpt"
    newer_worse = tmp_path / "train" / "runs" / "new" / "checkpoints" / "epoch_002.ckpt"
    save_checkpoint(older_better, 0.9)
    save_checkpoint(newer_worse, 0.8)
    newer_worse.touch()

    load_best_checkpoint(tmp_path)

    load_model.assert_called_once_with(older_better, weights_only=False)
