import pandas as pd

from ames import settings
from ames.eval import save_prediction_batches


def test_save_predictions_preserves_duplicate_smiles_and_creates_directory(tmp_path):
    prediction = [1, *([0] * (settings.NUM_LABELS - 1))]
    rows = [["CCO", *prediction], ["CCO", *prediction]]

    save_prediction_batches([[rows], [rows], [rows]], tmp_path)

    saved = pd.read_csv(tmp_path / "csv" / "test_predictions.csv")
    assert saved.columns.tolist() == ["smiles", *settings.SMARTS_NAMES]
    assert saved["smiles"].tolist() == ["CCO", "CCO"]
