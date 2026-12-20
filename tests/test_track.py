import pytest

from src.track import track_run


def test_track_existing_run(tmp_path):
    (tmp_path / "dev_mlflow.json").write_text("{}")

    with pytest.raises(FileExistsError):
        track_run(tmp_path, "dev", allow_dirty=True)


def test_reproduction_commands():
    from src.track import reproduction_commands

    manifest = {
        "sources": {
            "train.csv": "data/train.csv",
            "dev.csv": "data/dev.csv",
            "cases.jsonl": "eval/cases.jsonl",
            "quality_gate.json": "configs/quality_gate.json"
        }
    }

    commands = reproduction_commands("runs/example", manifest, "candidate", "eval")

    assert "--model candidate" in commands["train"]
    assert "--dataset eval" in commands["evaluate"]
    assert "src.validate" in commands["validate"]
    assert "src.publish" in commands["publish"]
    assert "--allow-dirty" not in commands["train"]
