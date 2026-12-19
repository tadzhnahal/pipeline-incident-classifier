from unittest.mock import Mock

import pytest

from src.data import LABELS
from src.evaluate import evaluate_cases


def make_cases():
    cases = []

    for label in LABELS:
        cases.append({
            "case_id": label,
            "case_type": "normal",
            "input": {"text": label},
            "expected_category": label,
            "expected_status": 200
        })

    cases.append({
        "case_id": "empty",
        "case_type": "invalid",
        "input": {"text": ""},
        "expected_category": None,
        "expected_status": 422
    })

    return cases


def test_correct_predictions():
    model = Mock()
    model.predict.side_effect = [[label] for label in LABELS]

    metrics, results = evaluate_cases(model, make_cases())

    assert metrics["macro_f1"] == 1.0
    assert metrics["accuracy"] == 1.0
    assert metrics["valid_processed"] == 4
    assert metrics["invalid_passed"] == 1
    assert model.predict.call_count == 4
    assert all(row["correct"] for row in results)


def test_wrong_predictions():
    model = Mock()
    model.predict.return_value = ["source"]

    metrics, _ = evaluate_cases(model, make_cases())

    assert metrics["macro_f1"] == pytest.approx(0.1)
    assert metrics["accuracy"] == 0.25


def test_model_error():
    model = Mock()
    model.predict.side_effect = RuntimeError("Test error")

    metrics, results = evaluate_cases(model, make_cases())

    assert metrics["macro_f1"] == 0
    assert metrics["valid_processed"] == 0
    assert metrics["invalid_passed"] == 1
    assert results[0]["actual_status"] == 500


def test_evaluate_saved_model(tmp_path):
    from src.prepare import prepare
    from src.train import train_model
    from src.evaluate import evaluate_run

    run_dir = tmp_path / "evaluation"

    prepare("data/train.csv", "data/dev.csv", "eval/cases.jsonl",
            "configs/quality_gate.json", run_dir)

    train_model(run_dir, "candidate", allow_dirty=True)
    metrics = evaluate_run(run_dir, "dev", allow_dirty=True)

    assert metrics["dataset"] == "dev"
    assert metrics["valid_processed"] == 40
    assert (run_dir / "dev_metrics.json").is_file()
    assert (run_dir / "dev_predictions.csv").is_file()

    with pytest.raises(FileExistsError):
        evaluate_run(run_dir, "dev", allow_dirty=True)
