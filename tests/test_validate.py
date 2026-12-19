import json
from pathlib import Path

import pytest

from src.validate import check_quality


@pytest.fixture
def gate():
    return json.loads(Path("configs/quality_gate.json").read_text())


@pytest.fixture
def metrics(gate):
    return {
        "dataset": "eval",
        "dataset_sha256": gate["eval_sha256"],
        "macro_f1": 0.80,
        "valid_count": 16,
        "valid_processed": 16,
        "invalid_count": 4,
        "invalid_passed": 4
    }


def test_gate_pass(gate, metrics):
    result = check_quality(metrics, gate)

    assert result["status"] == "PASS"
    assert result["failed_checks"] == []


@pytest.mark.parametrize("changes", [
    {"macro_f1": 0.799999},
    {"macro_f1": float("nan")},
    {"valid_count": 15},
    {"valid_processed": 15},
    {"invalid_count": 3},
    {"invalid_passed": 3},
    {"dataset": "dev"},
    {"dataset_sha256": "changed"}
])
def test_gate_fail(gate, metrics, changes):
    metrics.update(changes)
    result = check_quality(metrics, gate)

    assert result["status"] == "FAIL"
    assert result["failed_checks"]
