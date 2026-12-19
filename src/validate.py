import argparse
import json
from pathlib import Path

from src.eval_data import read_eval
from src.prepare import file_hash, git_value
from src.train import read_manifest, model_hashes
import math


def check_quality(metrics, gate):
    score = metrics.get("macro_f1")
    valid_score = type(score) in (int, float) and math.isfinite(score) and 0 <= score <= 1

    invalid_passed = metrics.get("invalid_passed")

    checks = {
        "dataset": metrics.get("dataset") == "eval",
        "eval_hash": metrics.get("dataset_sha256") == gate["eval_sha256"],
        "macro_f1": valid_score and score >= gate["min_macro_f1"],
        "valid_count": metrics.get("valid_count") == gate["expected_valid_cases"],
        "valid_processed": metrics.get("valid_processed") == gate["expected_valid_cases"],
        "invalid_count": metrics.get("invalid_count") == gate["expected_invalid_cases"],
        "invalid_passed": type(invalid_passed) is int and
        gate["required_invalid_passes"] <= invalid_passed <= gate["expected_invalid_cases"]
    }

    failed = [name for name, passed in checks.items() if not passed]

    return {
        "status": "FAIL" if failed else "PASS",
        "macro_f1": score if valid_score else None,
        "min_macro_f1": gate["min_macro_f1"],
        "checks": checks,
        "failed_checks": failed
    }


def validate_run(run_dir):
    run_dir = Path(run_dir)
    output = run_dir / "validation.json"

    if output.exists():
        raise FileExistsError("Validation result already exists")

    manifest = read_manifest(run_dir)

    if manifest["git_commit"] != git_value("rev-parse", "HEAD"):
        raise ValueError("Code changed after preparation")

    if manifest["git_dirty"] or git_value("status", "--porcelain"):
        raise ValueError("Commit changes before validation")

    training_path = run_dir / "training.json"
    metrics_path = run_dir / "metrics.json"
    predictions_path = run_dir / "predictions.csv"
    gate_path = run_dir / "prepared/quality_gate.json"
    eval_path = run_dir / "prepared/cases.jsonl"

    training = json.loads(training_path.read_text())
    metrics = json.loads(metrics_path.read_text())
    gate = json.loads(gate_path.read_text())

    if file_hash(gate_path) != file_hash("configs/quality_gate.json"):
        raise ValueError("Quality gate configuration changed")

    read_eval(eval_path, gate)

    if training["manifest_sha256"] != file_hash(run_dir / "manifest.json"):
        raise ValueError("Manifest changed after training")

    if training["model_hashes"] != model_hashes(run_dir / "model"):
        raise ValueError("Model files changed")

    if metrics["training_sha256"] != file_hash(training_path):
        raise ValueError("Training metadata changed")

    if metrics["predictions_sha256"] != file_hash(predictions_path):
        raise ValueError("Predictions changed")

    if metrics["dataset_sha256"] != file_hash(eval_path):
        raise ValueError("Evaluation dataset changed")

    if metrics["model_name"] != training["model_name"]:
        raise ValueError("Model name mismatch")

    result = check_quality(metrics, gate)

    result["run_id"] = manifest["run_id"]
    result["model_name"] = training["model_name"]
    result["git_commit"] = manifest["git_commit"]
    result["manifest_sha256"] = file_hash(run_dir / "manifest.json")
    result["training_sha256"] = file_hash(training_path)
    result["metrics_sha256"] = file_hash(metrics_path)
    result["predictions_sha256"] = file_hash(predictions_path)
    result["gate_sha256"] = file_hash(gate_path)
    result["eval_sha256"] = file_hash(eval_path)

    output.write_text(json.dumps(result, indent=4) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()

    try:
        result = validate_run(args.run_dir)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print("Validation error:", exc)
        return 1

    print("Quality gate:", result["status"])

    for check in result["failed_checks"]:
        print("Failed check:", check)

    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
