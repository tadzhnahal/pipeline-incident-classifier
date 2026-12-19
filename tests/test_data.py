import json
from pathlib import Path

import pandas as pd
import pytest

from src.data import read_dataset, load_datasets, read_eval, check_eval_overlap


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


def test_eval():
    gate = json.loads(Path("configs/quality_gate.json").read_text())
    cases = read_eval("eval/cases.jsonl", gate)
    train, dev = load_datasets("data/train.csv", "data/dev.csv")

    check_eval_overlap(cases, train, dev)

    assert len(cases) == 20


def test_changed_eval(tmp_path):
    gate = json.loads(Path("configs/quality_gate.json").read_text())
    path = tmp_path / "cases.jsonl"

    path.write_bytes(Path("eval/cases.jsonl").read_bytes() + b"\n")

    with pytest.raises(ValueError, match="Eval hash mismatch"):
        read_eval(path, gate)
