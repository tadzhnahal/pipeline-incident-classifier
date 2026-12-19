import json
from pathlib import Path

import pytest

from src.data import load_datasets
from src.eval_data import read_eval, check_eval_overlap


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
