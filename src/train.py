import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import mlflow.sklearn
from mlflow.models import infer_signature

from src.data import read_dataset
from src.models import build_baseline, build_candidate, build_dummy
from src.prepare import file_hash, git_value


def read_manifest(run_dir):
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())

    for name, checksum in manifest["output_hashes"].items():
        if file_hash(run_dir / "prepared" / name) != checksum:
            raise ValueError(f"Prepared file changed: {name}")

    return manifest


def model_hashes(model_dir):
    return {
        str(path.relative_to(model_dir)): file_hash(path)
        for path in sorted(model_dir.rglob("*")) if path.is_file()
    }


def train_model(run_dir, model_name, allow_dirty=False):
    run_dir = Path(run_dir)
    manifest = read_manifest(run_dir)

    if manifest["git_commit"] != git_value("rev-parse", "HEAD"):
        raise ValueError("Code changed after preparation")

    if not allow_dirty and (manifest["git_dirty"] or git_value("status", "--porcelain")):
        raise ValueError("Commit changes before training")

    if manifest["python_version"] != platform.python_version():
        raise ValueError("Python version changed")

    for name, installed_version in manifest["libraries"].items():
        if version(name) != installed_version:
            raise ValueError(f"Library version changed: {name}")

    builders = {"baseline": build_baseline, "candidate": build_candidate, "dummy": build_dummy}
    model_dir = run_dir / "model"

    if model_dir.exists() or (run_dir / "training.json").exists():
        raise FileExistsError("Model already exists for this run")

    train = read_dataset(run_dir / "prepared/train.csv")
    model = builders[model_name]()

    started = perf_counter()
    model.fit(train["text"], train["label"])
    duration = perf_counter() - started

    example = train["text"].head(1).tolist()
    expected = model.predict(example)
    signature = infer_signature(example, expected)

    mlflow.sklearn.save_model(
        model, str(model_dir),
        serialization_format="skops",
        signature=signature,
        pip_requirements=str(run_dir / "prepared/requirements.txt")
    )

    restored = mlflow.sklearn.load_model(str(model_dir.resolve()))

    if list(restored.predict(example)) != list(expected):
        raise ValueError("Prediction changed after saving the model")

    params = {
        name: value for name, value in model.get_params().items()
        if isinstance(value, (str, int, float, bool, tuple, type(None)))
    }

    result = {
        "model_name": model_name,
        "params": params,
        "training_seconds": duration,
        "manifest_sha256": file_hash(run_dir / "manifest.json"),
        "serialization_format": "skops",
        "model_hashes": model_hashes(model_dir)
    }

    (run_dir / "training.json").write_text(json.dumps(result, indent=4) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--model", choices=["baseline", "candidate", "dummy"], required=True)
    parser.add_argument("--allow-dirty", action="store_true")

    args = parser.parse_args()
    result = train_model(args.run_dir, args.model, args.allow_dirty)

    print("Training completed:", result["model_name"])
    print("Training time:", result["training_seconds"])
