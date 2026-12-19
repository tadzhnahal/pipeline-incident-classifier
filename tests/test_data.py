import pandas as pd
import pytest

from src.data import read_dataset, load_datasets


def test_load_datasets():
    train, dev = load_datasets("data/train.csv", "data/dev.csv")

    assert len(train) == 160
    assert len(dev) == 40


def test_overlapping_datasets():
    with pytest.raises(ValueError, match="IDs overlap"):
        load_datasets("data/train.csv", "data/train.csv")


def test_duplicate_text(tmp_path):
    df = pd.read_csv("data/train.csv")
    df.loc[1, "text"] = df.loc[0, "text"].upper()

    path = tmp_path / "duplicate.csv"
    df.to_csv(path, index=False)

    with pytest.raises(ValueError, match="duplicate texts"):
        read_dataset(path)
