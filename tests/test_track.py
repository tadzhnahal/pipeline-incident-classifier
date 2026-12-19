import pytest

from src.track import track_run


def test_track_existing_run(tmp_path):
    (tmp_path / "dev_mlflow.json").write_text("{}")

    with pytest.raises(FileExistsError):
        track_run(tmp_path, "dev", allow_dirty=True)
