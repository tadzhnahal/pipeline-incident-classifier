import mlflow.sklearn
import pytest

from src.prepare import prepare
from src.train import train_model
from src.data import LABELS


@pytest.mark.parametrize("model_name", ["baseline", "candidate", "dummy"])
def test_train(tmp_path, model_name):
    run_dir = tmp_path / model_name

    prepare("data/train.csv", "data/dev.csv", "eval/cases.jsonl",
            "configs/quality_gate.json", run_dir)

    result = train_model(run_dir, model_name, allow_dirty=True)
    model = mlflow.sklearn.load_model(str(run_dir / "model"))

    assert result["model_name"] == model_name
    assert (run_dir / "training.json").is_file()
    assert model.predict(["Connection refused"])[0] in LABELS


def test_train_changed_data(tmp_path):
    run_dir = tmp_path / "changed_data"

    prepare("data/train.csv", "data/dev.csv", "eval/cases.jsonl",
            "configs/quality_gate.json", run_dir)

    path = run_dir / "prepared/train.csv"
    path.write_bytes(path.read_bytes() + b"\n")

    with pytest.raises(ValueError, match="Prepared file changed"):
        train_model(run_dir, "baseline", allow_dirty=True)
