import argparse
from pathlib import Path
from time import perf_counter

import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline

from src.data import read_dataset
from src.run import check_code, check_environment, file_hash, model_hashes, read_manifest, write_json


def build_baseline():
    vectorizer = CountVectorizer()
    classifier = MultinomialNB(alpha=1.0)

    return Pipeline([("vectorizer", vectorizer), ("classifier", classifier)])


def build_candidate():
    words = TfidfVectorizer(ngram_range=(1, 2))
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))

    features = FeatureUnion([("words", words), ("chars", chars)])
    classifier = LogisticRegression(alpha=0.2, max_iter=1000, random_state=42)

    return Pipeline([("features", features), ("classifier", classifier)])


def build_dummy():
    vectorizer = CountVectorizer()
    classifier = DummyClassifier(strategy="most_frequent")

    return Pipeline([("vectorizer", vectorizer), ("classifier", classifier)])


def train_model(run_dir, model_name, allow_dirty=False):
    run_dir = Path(run_dir)
    manifest = read_manifest(run_dir)

    check_code(manifest, "training", allow_dirty)
    check_environment(manifest)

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

    write_json(run_dir / "training.json", result)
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
