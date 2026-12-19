import argparse
import json
import os
import shlex
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow

from src.data import LABELS
from src.prepare import file_hash, git_value
from src.train import read_manifest, model_hashes


def reproduction_commands(run_dir, manifest, model_name, dataset, allow_dirty=False):
    run_dir = str(run_dir)
    sources = manifest["sources"]

    commands = {
        "prepare": [
            "python", "-m", "src.prepare",
            "--train", sources["train.csv"],
            "--dev", sources["dev.csv"],
            "--eval-file", sources["cases.jsonl"],
            "--gate", sources["quality_gate.json"],
            "--run-dir", run_dir
        ],
        "train": ["python", "-m", "src.train", "--run-dir", run_dir, "--model", model_name],
        "evaluate": ["python", "-m", "src.evaluate", "--run-dir", run_dir, "--dataset", dataset],
        "track": ["python", "-m", "src.track", "--run-dir", run_dir, "--dataset", dataset]
    }

    if dataset == "eval":
        commands["validate"] = ["python", "-m", "src.validate", "--run-dir", run_dir]

    if allow_dirty:
        for name in ["train", "evaluate", "track"]:
            commands[name].append("--allow-dirty")

    return {name: shlex.join(args) for name, args in commands.items()}


def track_run(run_dir, dataset="eval", allow_dirty=False):
    run_dir = Path(run_dir)

    prefix = "dev_" if dataset == "dev" else ""
    output = run_dir / f"{prefix}mlflow.json"

    if output.exists():
        raise FileExistsError("Run already logged to MLflow")

    manifest = read_manifest(run_dir)
    training_path = run_dir / "training.json"
    metrics_path = run_dir / f"{prefix}metrics.json"
    predictions_path = run_dir / f"{prefix}predictions.csv"

    training = json.loads(training_path.read_text())
    metrics = json.loads(metrics_path.read_text())

    if manifest["git_commit"] != git_value("rev-parse", "HEAD"):
        raise ValueError("Code changed after preparation")

    dirty = manifest["git_dirty"] or bool(git_value("status", "--porcelain"))

    if dirty and not (dataset == "dev" and allow_dirty):
        raise ValueError("Commit changes before logging")

    if training["manifest_sha256"] != file_hash(run_dir / "manifest.json"):
        raise ValueError("Manifest changed")

    if training["model_hashes"] != model_hashes(run_dir / "model"):
        raise ValueError("Model files changed")

    if metrics["training_sha256"] != file_hash(training_path):
        raise ValueError("Training metadata changed")

    if metrics["predictions_sha256"] != file_hash(predictions_path):
        raise ValueError("Predictions changed")

    if metrics["dataset"] != dataset or metrics["model_name"] != training["model_name"]:
        raise ValueError("Evaluation metadata mismatch")

    data_name = "dev.csv" if dataset == "dev" else "cases.jsonl"

    if metrics["dataset_sha256"] != file_hash(run_dir / "prepared" / data_name):
        raise ValueError("Evaluation data changed")

    commands = reproduction_commands(run_dir, manifest, training["model_name"], dataset, allow_dirty)

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    experiment_name = "pipeline-incident-classifier"

    if dataset == "dev":
        experiment_name += "-dev"

    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=manifest["run_id"]) as run:
        mlflow.log_params({name: str(value) for name, value in training["params"].items()})
        mlflow.log_param("model_name", training["model_name"])
        mlflow.log_param("serialization_format", training["serialization_format"])

        mlflow.set_tags({
            "pipeline_run_id": manifest["run_id"],
            "git_commit": manifest["git_commit"],
            "git_dirty": str(manifest["git_dirty"]),
            "dataset": dataset,
            "python_version": manifest["python_version"],
            "train_sha256": manifest["input_hashes"]["train.csv"],
            "eval_sha256": manifest["input_hashes"]["cases.jsonl"],
            "requirements_sha256": manifest["input_hashes"]["requirements.txt"],
            "gate_sha256": manifest["input_hashes"]["quality_gate.json"]
        })

        names = ["macro_f1", "accuracy", "valid_count", "valid_processed",
                 "invalid_count", "invalid_passed"]

        mlflow.log_metrics({name: metrics[name] for name in names})
        mlflow.log_metric("training_seconds", training["training_seconds"])

        for label in LABELS:
            mlflow.log_metric(f"{label}_f1", metrics["classification_report"][label]["f1-score"])

        for path in [run_dir / "manifest.json", training_path, metrics_path, predictions_path,
                     run_dir / "prepared/quality_gate.json", run_dir / "prepared/requirements.txt"]:
            mlflow.log_artifact(str(path), artifact_path="reports")

        mlflow.log_dict(commands, "reports/commands.json")
        mlflow.log_artifacts(str(run_dir / "model"), artifact_path="model")

        run_id = run.info.run_id
        model_uri = f"runs:/{run_id}/model"

        with TemporaryDirectory() as temp_dir:
            downloaded = mlflow.artifacts.download_artifacts(
                artifact_uri=model_uri, dst_path=temp_dir)

            if model_hashes(Path(downloaded)) != training["model_hashes"]:
                raise ValueError("Downloaded model differs from saved model")

    result = {
        "tracking_uri": tracking_uri,
        "experiment_id": experiment.experiment_id,
        "experiment_name": experiment_name,
        "run_id": run_id,
        "model_uri": model_uri,
        "commands": commands,
        "training_sha256": file_hash(training_path),
        "metrics_sha256": file_hash(metrics_path)
    }

    output.write_text(json.dumps(result, indent=4) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--dataset", choices=["dev", "eval"], default="eval")
    parser.add_argument("--allow-dirty", action="store_true")

    args = parser.parse_args()
    result = track_run(args.run_dir, args.dataset, args.allow_dirty)

    print("MLflow run ID:", result["run_id"])
    print("Model URI:", result["model_uri"])
