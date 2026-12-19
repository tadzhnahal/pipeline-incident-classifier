import pytest

from src.prepare import prepare
from src.run import file_hash


def test_prepare(tmp_path):
    run_dir = tmp_path / "test_run"

    manifest = prepare("data/train.csv", "data/dev.csv", "eval/cases.jsonl",
                       "configs/quality_gate.json", run_dir)

    assert manifest["counts"] == {"train": 160, "dev": 40, "eval": 20}
    assert (run_dir / "manifest.json").is_file()

    for name, checksum in manifest["output_hashes"].items():
        assert file_hash(run_dir / "prepared" / name) == checksum

    assert file_hash(run_dir / "prepared/cases.jsonl") == file_hash("eval/cases.jsonl")


def test_prepare_existing_run(tmp_path):
    run_dir = tmp_path / "existing_run"
    run_dir.mkdir()

    with pytest.raises(FileExistsError):
        prepare("data/train.csv", "data/dev.csv", "eval/cases.jsonl",
                "configs/quality_gate.json", run_dir)
