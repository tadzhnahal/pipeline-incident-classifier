import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

import mlflow.sklearn
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src.data import LABELS, read_dataset
from src.prediction import InvalidTextError, predict_category
from src.eval_data import read_eval
from src.prepare import file_hash, git_value
from src.train import read_manifest, model_hashes


def evaluate_cases(model, cases):
    results = []

    for case in cases:
        prediction = None
        error = None

        try:
            prediction = predict_category(model, case["input"]["text"])

            if prediction not in LABELS:
                raise ValueError("Unknown category")

            status = 200
        except InvalidTextError:
            status = 422
            error = "InvalidTextError"
        except Exception as exc:
            status = 500
            prediction = None
            error = type(exc).__name__

        correct = status == case["expected_status"] and prediction == case["expected_category"]

        results.append({
            "case_id": case["case_id"],
            "case_type": case["case_type"],
            "expected_category": case["expected_category"],
            "predicted_category": prediction,
            "expected_status": case["expected_status"],
            "actual_status": status,
            "correct": correct,
            "error": error
        })

    valid = [row for row in results if row["expected_status"] == 200]
    invalid = [row for row in results if row["expected_status"] == 422]

    if not valid:
        raise ValueError("No valid cases to evaluate")

    expected = [row["expected_category"] for row in valid]
    predicted = [row["predicted_category"] or "__error__" for row in valid]

    matrix_labels = LABELS.copy()

    if "__error__" in predicted:
        matrix_labels.append("__error__")

    metrics = {
        "macro_f1": f1_score(expected, predicted, labels=LABELS, average="macro", zero_division=0),
        "accuracy": accuracy_score(expected, predicted),
        "valid_count": len(valid),
        "valid_processed": sum(row["actual_status"] == 200 for row in valid),
        "invalid_count": len(invalid),
        "invalid_passed": sum(row["correct"] for row in invalid),
        "classification_report": classification_report(
            expected, predicted, labels=LABELS, output_dict=True, zero_division=0),
        "confusion_matrix": {
            "labels": matrix_labels,
            "values": confusion_matrix(expected, predicted, labels=matrix_labels).tolist()
        }
    }

    return metrics, results


def evaluate_run(run_dir, dataset="eval", allow_dirty=False):
    run_dir = Path(run_dir)
    manifest = read_manifest(run_dir)
    training_path = run_dir / "training.json"
    training = json.loads(training_path.read_text())
    model_dir = run_dir / "model"

    if manifest["git_commit"] != git_value("rev-parse", "HEAD"):
        raise ValueError("Code changed after preparation")

    dirty = manifest["git_dirty"] or bool(git_value("status", "--porcelain"))

    if dirty and not (dataset == "dev" and allow_dirty):
        raise ValueError("Commit changes before evaluation")

    if manifest["python_version"] != platform.python_version():
        raise ValueError("Python version changed")

    for name, installed_version in manifest["libraries"].items():
        if version(name) != installed_version:
            raise ValueError(f"Library version changed: {name}")

    if training["manifest_sha256"] != file_hash(run_dir / "manifest.json"):
        raise ValueError("Manifest changed after training")

    if training["model_hashes"] != model_hashes(model_dir):
        raise ValueError("Model files changed")

    prepared = run_dir / "prepared"

    if dataset == "dev":
        data_path = prepared / "dev.csv"
        dev = read_dataset(data_path)

        cases = [{
            "case_id": str(row.incident_id),
            "case_type": "dev",
            "input": {"text": row.text},
            "expected_category": row.label,
            "expected_status": 200
        } for row in dev.itertuples(index=False)]

        metrics_path = run_dir / "dev_metrics.json"
        predictions_path = run_dir / "dev_predictions.csv"

    elif dataset == "eval":
        data_path = prepared / "cases.jsonl"
        gate = json.loads((prepared / "quality_gate.json").read_text())
        cases = read_eval(data_path, gate)

        metrics_path = run_dir / "metrics.json"
        predictions_path = run_dir / "predictions.csv"
    else:
        raise ValueError("Unknown dataset")

    if metrics_path.exists() or predictions_path.exists():
        raise FileExistsError("Evaluation results already exist")

    model = mlflow.sklearn.load_model(str(model_dir.resolve()))
    metrics, results = evaluate_cases(model, cases)

    pd.DataFrame(results).to_csv(predictions_path, index=False)

    metrics["dataset"] = dataset
    metrics["model_name"] = training["model_name"]
    metrics["dataset_sha256"] = file_hash(data_path)
    metrics["training_sha256"] = file_hash(training_path)
    metrics["predictions_sha256"] = file_hash(predictions_path)

    metrics_path.write_text(json.dumps(metrics, indent=4) + "\n")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--dataset", choices=["dev", "eval"], default="eval")
    parser.add_argument("--allow-dirty", action="store_true")

    args = parser.parse_args()
    metrics = evaluate_run(args.run_dir, args.dataset, args.allow_dirty)

    print("Dataset:", metrics["dataset"])
    print("Model:", metrics["model_name"])
    print("Macro F1:", metrics["macro_f1"])
    print("Accuracy:", metrics["accuracy"])
