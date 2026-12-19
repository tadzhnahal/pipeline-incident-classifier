import argparse
import platform
import shutil
from importlib.metadata import version
from pathlib import Path

from src.data import load_datasets, read_eval, check_eval_overlap
from src.run import file_hash, git_value, read_json, write_json


def prepare(train_path, dev_path, eval_path, gate_path, run_dir):
    sources = {
        "train.csv": train_path,
        "dev.csv": dev_path,
        "cases.jsonl": eval_path,
        "quality_gate.json": gate_path,
        "requirements.txt": "requirements.txt"
    }

    input_hashes = {name: file_hash(path) for name, path in sources.items()}

    gate = read_json(gate_path)
    train, dev = load_datasets(train_path, dev_path)
    cases = read_eval(eval_path, gate)

    check_eval_overlap(cases, train, dev)

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)

    prepared = run_dir / "prepared"
    prepared.mkdir()

    train.to_csv(prepared / "train.csv", index=False)
    dev.to_csv(prepared / "dev.csv", index=False)

    for name in ["cases.jsonl", "quality_gate.json", "requirements.txt"]:
        shutil.copyfile(sources[name], prepared / name)

    if input_hashes != {name: file_hash(path) for name, path in sources.items()}:
        raise ValueError("Inputs changed during preparation")

    manifest = {
        "run_id": run_dir.name,
        "git_commit": git_value("rev-parse", "HEAD"),
        "git_dirty": bool(git_value("status", "--porcelain")),
        "python_version": platform.python_version(),
        "libraries": {name: version(name) for name in ["pandas", "numpy", "scikit-learn", "mlflow"]},
        "sources": {name: str(path) for name, path in sources.items()},
        "input_hashes": input_hashes,
        "output_hashes": {name: file_hash(prepared / name) for name in sources},
        "counts": {"train": len(train), "dev": len(dev), "eval": len(cases)}
    }

    write_json(run_dir / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--train", default="data/train.csv")
    parser.add_argument("--dev", default="data/dev.csv")
    parser.add_argument("--eval-file", default="eval/cases.jsonl")
    parser.add_argument("--gate", default="configs/quality_gate.json")
    parser.add_argument("--run-dir", required=True)

    args = parser.parse_args()

    manifest = prepare(args.train, args.dev, args.eval_file, args.gate, args.run_dir)

    print("Data preparation completed")
    print(manifest["counts"])
    print("Run directory:", args.run_dir)
