import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.run import file_hash, model_hashes, read_json, read_manifest, read_metrics, read_release, read_training, write_json
from src.validate import check_quality

REGISTERED_MODEL_NAME = "pipeline-incident-classifier"


def read_validated_run(run_dir):
    run_dir = Path(run_dir)
    validation = read_json(run_dir / "validation.json")

    if validation["status"] != "PASS":
        raise ValueError("Quality gate did not pass")

    files = {
        "manifest_sha256": "manifest.json",
        "training_sha256": "training.json",
        "metrics_sha256": "metrics.json",
        "predictions_sha256": "predictions.csv",
        "gate_sha256": "prepared/quality_gate.json",
        "eval_sha256": "prepared/cases.jsonl",
        "mlflow_sha256": "mlflow.json"
    }

    for name, filename in files.items():
        if validation[name] != file_hash(run_dir / filename):
            raise ValueError(f"Hash mismatch: {filename}")

    manifest = read_manifest(run_dir)
    training = read_training(run_dir)
    metrics = read_metrics(run_dir, "eval")
    tracking = read_json(run_dir / "mlflow.json")
    gate = read_json(run_dir / "prepared/quality_gate.json")

    if manifest["git_dirty"]:
        raise ValueError("Model was trained with uncommitted changes")

    if validation["gate_sha256"] != file_hash("configs/quality_gate.json"):
        raise ValueError("Quality gate configuration changed")

    quality = check_quality(metrics, gate)

    if quality["status"] != "PASS":
        raise ValueError("Quality gate did not pass")

    for name, value in quality.items():
        if validation[name] != value:
            raise ValueError("Validation result mismatch")

    expected = {
        "run_id": manifest["run_id"],
        "git_commit": manifest["git_commit"],
        "model_name": training["model_name"],
        "mlflow_run_id": tracking["run_id"]
    }

    for name, value in expected.items():
        if validation[name] != value:
            raise ValueError(f"Validation metadata mismatch: {name}")

    if tracking["experiment_name"] != REGISTERED_MODEL_NAME:
        raise ValueError("Unexpected MLflow experiment")

    if tracking["model_uri"] != f'runs:/{tracking["run_id"]}/model':
        raise ValueError("Model URI mismatch")

    return manifest, training, tracking, validation


def verify_tracking(tracking, training, validation):
    mlflow.set_tracking_uri(tracking["tracking_uri"])
    mlflow.set_registry_uri(tracking["tracking_uri"])

    client = MlflowClient()
    run = client.get_run(tracking["run_id"])

    if run.info.status != "FINISHED":
        raise ValueError("MLflow run is not finished")

    if run.info.experiment_id != tracking["experiment_id"]:
        raise ValueError("MLflow experiment mismatch")

    expected_tags = {
        "git_commit": validation["git_commit"],
        "pipeline_run_id": validation["run_id"],
        "dataset": "eval",
        "quality_gate": "PASS"
    }

    for name, value in expected_tags.items():
        if run.data.tags.get(name) != value:
            raise ValueError(f"MLflow tag mismatch: {name}")

    if run.data.metrics.get("quality_gate_passed") != 1:
        raise ValueError("MLflow quality gate did not pass")

    if run.data.metrics.get("macro_f1") != validation["macro_f1"]:
        raise ValueError("MLflow metric mismatch")

    with TemporaryDirectory() as temp_dir:
        report = client.download_artifacts(tracking["run_id"], "reports/validation.json", temp_dir)

        if read_json(report) != validation:
            raise ValueError("MLflow validation report mismatch")

        model_dir = client.download_artifacts(tracking["run_id"], "model", temp_dir)

        if model_hashes(Path(model_dir)) != training["model_hashes"]:
            raise ValueError("MLflow model files changed")

    return client, run


def register_or_reuse(client, tracking, validation):
    run_id = tracking["run_id"]
    query = f"name = '{REGISTERED_MODEL_NAME}' AND run_id = '{run_id}'"

    versions = client.search_model_versions(query)

    if len(versions) > 1:
        raise ValueError("Several registered versions for the same run")

    if versions:
        return versions[0]

    tags = {
        "quality_gate": "PASS",
        "git_commit": validation["git_commit"],
        "model_type": validation["model_name"]
    }

    return mlflow.register_model(tracking["model_uri"], REGISTERED_MODEL_NAME, tags=tags)


def export_release(run_dir, publication, releases_dir):
    run_dir = Path(run_dir)
    releases_dir = Path(releases_dir)
    destination = releases_dir / publication["registry_version"]

    if destination.exists():
        if read_release(destination) != publication:
            raise ValueError("Existing release metadata mismatch")
        return destination

    releases_dir.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=releases_dir) as temp_dir:
        staged = Path(temp_dir) / "release"
        staged.mkdir()

        shutil.copytree(run_dir / "model", staged / "model")
        shutil.copyfile(run_dir / "validation.json", staged / "validation.json")
        write_json(staged / "release.json", publication)

        read_release(staged)
        staged.rename(destination)

    return destination


def publish_run(run_dir, releases_dir="releases"):
    run_dir = Path(run_dir)
    manifest, training, tracking, validation = read_validated_run(run_dir)
    client, run = verify_tracking(tracking, training, validation)

    output = run_dir / "publication.json"

    if output.exists():
        version = read_json(output)["registry_version"]
    else:
        version = register_or_reuse(client, tracking, validation).version

    registered = client.get_model_version(REGISTERED_MODEL_NAME, version)

    if registered.run_id != tracking["run_id"]:
        raise ValueError("Registered model run mismatch")

    if registered.status != "READY":
        raise ValueError("Registered model is not ready")

    expected_source = run.info.artifact_uri.rstrip("/") + "/model"

    if registered.source not in [expected_source, tracking["model_uri"]]:
        raise ValueError("Registered model source mismatch")

    result = {
        "run_id": manifest["run_id"],
        "model_name": training["model_name"],
        "git_commit": manifest["git_commit"],
        "mlflow_run_id": tracking["run_id"],
        "tracking_uri": tracking["tracking_uri"],
        "registry_model_name": REGISTERED_MODEL_NAME,
        "registry_version": str(registered.version),
        "registry_uri": f"models:/{REGISTERED_MODEL_NAME}/{registered.version}",
        "macro_f1": validation["macro_f1"],
        "validation_sha256": file_hash(run_dir / "validation.json"),
        "model_hashes": training["model_hashes"]
    }

    if output.exists() and read_json(output) != result:
        raise ValueError("Publication metadata mismatch")

    export_release(run_dir, result, releases_dir)

    if not output.exists():
        temporary = output.with_suffix(".tmp")
        write_json(temporary, result)
        temporary.replace(output)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--releases-dir", default="releases")
    args = parser.parse_args()

    try:
        result = publish_run(args.run_dir, args.releases_dir)
    except (OSError, ValueError, KeyError, TypeError, MlflowException) as exc:
        print("Publication blocked:", exc)
        return 1

    print("Published model:", result["registry_uri"])
    print("MLflow run ID:", result["mlflow_run_id"])
    print("Release directory:", Path(args.releases_dir) / result["registry_version"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
