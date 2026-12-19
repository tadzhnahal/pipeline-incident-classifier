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


@pytest.mark.parametrize("status, exit_code", [("PASS", 0), ("FAIL", 1)])
def test_validation_exit_code(monkeypatch, status, exit_code):
    from src.validate import main

    def fake_validation(run_dir):
        return {"status": status, "failed_checks": []}

    monkeypatch.setattr("src.validate.validate_run", fake_validation)
    monkeypatch.setattr("sys.argv", ["validate", "--run-dir", "unused"])

    assert main() == exit_code


def test_validation_missing_run(monkeypatch, tmp_path):
    from src.validate import main

    monkeypatch.setattr("sys.argv", ["validate", "--run-dir", str(tmp_path)])

    assert main() == 1


@pytest.mark.parametrize("status, passed", [("PASS", 1), ("FAIL", 0)])
def test_log_validation(monkeypatch, status, passed):
    from unittest.mock import Mock
    from src.validate import log_validation

    client = Mock()
    run = client.get_run.return_value
    run.info.experiment_id = "1"
    run.info.status = "FINISHED"
    run.data.tags = {
        "pipeline_run_id": "test-run",
        "dataset": "eval",
        "git_commit": "test-commit"
    }

    log_dict = Mock()

    monkeypatch.setattr("src.validate.mlflow.MlflowClient", lambda: client)
    monkeypatch.setattr("src.validate.mlflow.set_tracking_uri", Mock())
    monkeypatch.setattr("src.validate.mlflow.log_dict", log_dict)

    tracking = {
        "tracking_uri": "http://127.0.0.1:5000",
        "experiment_id": "1",
        "run_id": "test-id"
    }

    result = {
        "run_id": "test-run",
        "git_commit": "test-commit",
        "status": status
    }

    log_validation(tracking, result)

    log_dict.assert_called_once_with(result, "reports/validation.json", run_id="test-id")
    client.set_tag.assert_called_once_with("test-id", "quality_gate", status)
    client.log_metric.assert_called_once_with("test-id", "quality_gate_passed", passed)
