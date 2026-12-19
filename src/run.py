import hashlib
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=4) + "\n", encoding="utf-8")


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_value(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def read_manifest(run_dir):
    run_dir = Path(run_dir)
    manifest = read_json(run_dir / "manifest.json")

    for name, checksum in manifest["output_hashes"].items():
        if file_hash(run_dir / "prepared" / name) != checksum:
            raise ValueError(f"Prepared file changed: {name}")

    return manifest


def model_hashes(model_dir):
    return {
        str(path.relative_to(model_dir)): file_hash(path)
        for path in sorted(model_dir.rglob("*")) if path.is_file()
    }


def check_code(manifest, action, allow_dirty=False):
    if manifest["git_commit"] != git_value("rev-parse", "HEAD"):
        raise ValueError("Code changed after preparation")

    if not allow_dirty and (manifest["git_dirty"] or git_value("status", "--porcelain")):
        raise ValueError(f"Commit changes before {action}")


def check_environment(manifest):
    if manifest["python_version"] != platform.python_version():
        raise ValueError("Python version changed")

    for name, installed_version in manifest["libraries"].items():
        if version(name) != installed_version:
            raise ValueError(f"Library version changed: {name}")


def read_training(run_dir):
    run_dir = Path(run_dir)
    training = read_json(run_dir / "training.json")

    if training["manifest_sha256"] != file_hash(run_dir / "manifest.json"):
        raise ValueError("Manifest changed after training")

    if training["model_hashes"] != model_hashes(run_dir / "model"):
        raise ValueError("Model files changed")

    return training


def read_metrics(run_dir, dataset):
    run_dir = Path(run_dir)
    prefix = "dev_" if dataset == "dev" else ""
    metrics = read_json(run_dir / f"{prefix}metrics.json")
    data_name = "dev.csv" if dataset == "dev" else "cases.jsonl"

    if metrics["training_sha256"] != file_hash(run_dir / "training.json"):
        raise ValueError("Training metadata changed")

    if metrics["predictions_sha256"] != file_hash(run_dir / f"{prefix}predictions.csv"):
        raise ValueError("Predictions changed")

    if metrics["dataset_sha256"] != file_hash(run_dir / "prepared" / data_name):
        raise ValueError("Evaluation data changed")

    return metrics


def read_release(release_dir):
    release_dir = Path(release_dir)
    metadata = read_json(release_dir / "release.json")
    validation_path = release_dir / "validation.json"

    if file_hash(validation_path) != metadata["validation_sha256"]:
        raise ValueError("Release validation report changed")

    if read_json(validation_path)["status"] != "PASS":
        raise ValueError("Release did not pass validation")

    if model_hashes(release_dir / "model") != metadata["model_hashes"]:
        raise ValueError("Release model files changed")

    return metadata
