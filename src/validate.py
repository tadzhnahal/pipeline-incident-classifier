import argparse
import math
from pathlib import Path

import mlflow

from src.data import read_eval
from src.run import check_code, file_hash, read_json, read_manifest, read_metrics, read_training, write_json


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


def log_validation(tracking, result):
    mlflow.set_tracking_uri(tracking["tracking_uri"])
    client = mlflow.MlflowClient()
    run_id = tracking["run_id"]
    run = client.get_run(run_id)

    if run.info.experiment_id != tracking["experiment_id"]:
        raise ValueError("MLflow experiment mismatch")

    if run.info.status != "FINISHED":
        raise ValueError("MLflow run is not finished")

    tags = run.data.tags

    if tags.get("pipeline_run_id") != result["run_id"] or tags.get("dataset") != "eval":
        raise ValueError("MLflow run mismatch")

    if tags.get("git_commit") != result["git_commit"]:
        raise ValueError("MLflow code version mismatch")

    mlflow.log_dict(result, "reports/validation.json", run_id=run_id)
    client.set_tag(run_id, "quality_gate", result["status"])
    client.log_metric(run_id, "quality_gate_passed", int(result["status"] == "PASS"))


def validate_run(run_dir):
    run_dir = Path(run_dir)
    output = run_dir / "validation.json"

    if output.exists():
        raise FileExistsError("Validation result already exists")

    manifest = read_manifest(run_dir)

    check_code(manifest, "validation")

    training_path = run_dir / "training.json"
    metrics_path = run_dir / "metrics.json"
    predictions_path = run_dir / "predictions.csv"
    gate_path = run_dir / "prepared/quality_gate.json"
    eval_path = run_dir / "prepared/cases.jsonl"

    gate = read_json(gate_path)

    if file_hash(gate_path) != file_hash("configs/quality_gate.json"):
        raise ValueError("Quality gate configuration changed")

    read_eval(eval_path, gate)

    training = read_training(run_dir)
    metrics = read_metrics(run_dir, "eval")

    if metrics["model_name"] != training["model_name"]:
        raise ValueError("Model name mismatch")

    tracking_path = run_dir / "mlflow.json"
    tracking = read_json(tracking_path)

    if tracking["experiment_name"] != "pipeline-incident-classifier":
        raise ValueError("Wrong MLflow experiment")

    if tracking["training_sha256"] != file_hash(training_path):
        raise ValueError("MLflow training metadata mismatch")

    if tracking["metrics_sha256"] != file_hash(metrics_path):
        raise ValueError("MLflow metrics mismatch")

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

    result["mlflow_run_id"] = tracking["run_id"]
    result["mlflow_sha256"] = file_hash(tracking_path)

    log_validation(tracking, result)

    write_json(output, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()

    try:
        result = validate_run(args.run_dir)
    except (OSError, ValueError, KeyError, TypeError, mlflow.exceptions.MlflowException) as exc:
        print("Validation error:", exc)
        return 1

    print("Quality gate:", result["status"])

    for check in result["failed_checks"]:
        print("Failed check:", check)

    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
