import pandas as pd

from ames import settings
from ames.eval import save_prediction_batches


def test_prediction_batches_are_flattened_and_saved_by_split(tmp_path):
    row = ["CCO", *([0] * len(settings.SMARTS_NAMES))]
    predictions = [
        [[row], [row]],
        [[row]],
        [[row]],
    ]

    save_prediction_batches(predictions, tmp_path)

    train = pd.read_csv(tmp_path / "csv" / "train_predictions.csv")
    val = pd.read_csv(tmp_path / "csv" / "val_predictions.csv")
    test = pd.read_csv(tmp_path / "csv" / "test_predictions.csv")
    assert list(train.columns) == ["smiles", *settings.SMARTS_NAMES]
    assert len(train) == 2
    assert len(val) == len(test) == 1
