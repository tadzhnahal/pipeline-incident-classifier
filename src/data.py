import hashlib
import json
from pathlib import Path

import pandas as pd

from src.prediction import InvalidTextError, validate_text

LABELS = ["source", "data_quality", "execution", "storage"]


def normalize_text(text):
    return " ".join(text.casefold().split())


def read_dataset(path):
    df = pd.read_csv(path)

    if df.columns.tolist() != ["incident_id", "text", "label"]:
        raise ValueError(f"{path}: invalid columns")

    if df.isna().any().any():
        raise ValueError(f"{path}: missing values")

    if not df["incident_id"].is_unique:
        raise ValueError(f"{path}: duplicate IDs")

    if set(df["label"]) != set(LABELS):
        raise ValueError(f"{path}: invalid labels")

    df["text"] = df["text"].map(validate_text)

    if not df["text"].map(normalize_text).is_unique:
        raise ValueError(f"{path}: duplicate texts")

    return df


def load_datasets(train_path, dev_path):
    train = read_dataset(train_path)
    dev = read_dataset(dev_path)

    if set(train["incident_id"]) & set(dev["incident_id"]):
        raise ValueError("Train and dev IDs overlap")

    train_texts = set(train["text"].map(normalize_text))
    dev_texts = set(dev["text"].map(normalize_text))

    if train_texts & dev_texts:
        raise ValueError("Train and dev texts overlap")

    return train, dev


def read_eval(path, gate):
    content = Path(path).read_bytes()

    if hashlib.sha256(content).hexdigest() != gate["eval_sha256"]:
        raise ValueError("Eval hash mismatch")

    cases = [json.loads(line) for line in content.splitlines()]
    ids = set()
    valid_count = 0
    invalid_count = 0

    for case in cases:
        if case["case_id"] in ids:
            raise ValueError("Duplicate eval ID")

        ids.add(case["case_id"])
        text = case["input"]["text"]

        try:
            validate_text(text)
        except InvalidTextError:
            if case["case_type"] != "invalid":
                raise ValueError("Invalid text in a valid case")

            if case["expected_category"] is not None or case["expected_status"] != 422:
                raise ValueError("Wrong result for invalid case")

            invalid_count += 1
        else:
            if case["case_type"] not in ["normal", "boundary"]:
                raise ValueError("Wrong case type")

            if case["expected_category"] not in LABELS or case["expected_status"] != 200:
                raise ValueError("Wrong result for valid case")

            valid_count += 1

    if valid_count != gate["expected_valid_cases"]:
        raise ValueError("Wrong number of valid cases")

    if invalid_count != gate["expected_invalid_cases"]:
        raise ValueError("Wrong number of invalid cases")

    return cases


def check_eval_overlap(cases, train, dev):
    texts = [normalize_text(case["input"]["text"]) for case in cases
             if case["case_type"] != "invalid"]

    if len(texts) != len(set(texts)):
        raise ValueError("Duplicate eval texts")

    data_texts = set(train["text"].map(normalize_text))
    data_texts.update(dev["text"].map(normalize_text))

    if set(texts) & data_texts:
        raise ValueError("Eval and datasets overlap")
