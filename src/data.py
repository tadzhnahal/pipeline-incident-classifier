import pandas as pd

from src.prediction import validate_text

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
