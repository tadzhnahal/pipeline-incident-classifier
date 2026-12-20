import json
from unittest.mock import Mock

import pytest

from src.publish import read_validated_run


def test_reject_failed_validation(tmp_path):
    path = tmp_path / "validation.json"
    path.write_text(json.dumps({"status": "FAIL"}))

    with pytest.raises(ValueError, match="Quality gate did not pass"):
        read_validated_run(tmp_path)


def test_reject_changed_manifest(tmp_path):
    (tmp_path / "manifest.json").write_text("{}")

    validation = {
        "status": "PASS",
        "manifest_sha256": "changed"
    }

    (tmp_path / "validation.json").write_text(json.dumps(validation))

    with pytest.raises(ValueError, match="Hash mismatch: manifest.json"):
        read_validated_run(tmp_path)


def test_register_new_version(monkeypatch):
    from src.publish import register_or_reuse

    client = Mock()
    client.search_model_versions.return_value = []

    register = Mock()
    monkeypatch.setattr("src.publish.mlflow.register_model", register)

    tracking = {"run_id": "test-run", "model_uri": "runs:/test-run/model"}
    validation = {"git_commit": "test-commit", "model_name": "candidate"}

    result = register_or_reuse(client, tracking, validation)

    assert result == register.return_value
    register.assert_called_once()


def test_reuse_registered_version(monkeypatch):
    from src.publish import register_or_reuse

    client = Mock()
    version = Mock()
    client.search_model_versions.return_value = [version]

    register = Mock()
    monkeypatch.setattr("src.publish.mlflow.register_model", register)

    tracking = {"run_id": "test-run", "model_uri": "runs:/test-run/model"}

    assert register_or_reuse(client, tracking, {}) == version
    register.assert_not_called()


def test_block_publication(tmp_path, monkeypatch):
    from src.publish import publish_run

    (tmp_path / "validation.json").write_text(json.dumps({"status": "FAIL"}))

    verify = Mock()
    monkeypatch.setattr("src.publish.verify_tracking", verify)

    with pytest.raises(ValueError, match="Quality gate did not pass"):
        publish_run(tmp_path)

    verify.assert_not_called()
    assert not (tmp_path / "publication.json").exists()


def make_publication(tmp_path):
    from src.run import file_hash, model_hashes

    run_dir = tmp_path / "run"
    model_dir = run_dir / "model"
    model_dir.mkdir(parents=True)

    (model_dir / "model.skops").write_bytes(b"test model")
    validation_path = run_dir / "validation.json"
    validation_path.write_text(json.dumps({"status": "PASS"}))

    publication = {
        "registry_version": "1",
        "model_hashes": model_hashes(model_dir),
        "validation_sha256": file_hash(validation_path)
    }

    return run_dir, publication


def test_export_release(tmp_path):
    from src.publish import export_release
    from src.run import read_release

    run_dir, publication = make_publication(tmp_path)

    release = export_release(run_dir, publication, tmp_path / "releases")

    assert read_release(release) == publication
    assert export_release(run_dir, publication, tmp_path / "releases") == release


def test_changed_release(tmp_path):
    from src.publish import export_release
    from src.run import read_release

    run_dir, publication = make_publication(tmp_path)

    release = export_release(run_dir, publication, tmp_path / "releases")
    (release / "model/model.skops").write_bytes(b"changed model")

    with pytest.raises(ValueError, match="Release model files changed"):
        read_release(release)


def test_publication_after_export(tmp_path, monkeypatch):
    from src.publish import publish_run

    manifest = {"run_id": "test-run", "git_commit": "test-commit"}
    training = {"model_name": "candidate", "model_hashes": {}}
    tracking = {
        "run_id": "test-id",
        "model_uri": "runs:/test-id/model",
        "tracking_uri": "http://127.0.0.1:5000"
    }
    validation = {"macro_f1": 0.9}

    (tmp_path / "validation.json").write_text(json.dumps(validation))
    publication_path = tmp_path / "publication.json"

    client = Mock()
    run = Mock()
    run.info.artifact_uri = "mlflow-artifacts:/1/test-id/artifacts"

    client.get_model_version.return_value = Mock(
        version=1,
        run_id="test-id",
        status="READY",
        source="runs:/test-id/model"
    )

    monkeypatch.setattr(
        "src.publish.read_validated_run",
        lambda path: (manifest, training, tracking, validation)
    )
    monkeypatch.setattr(
        "src.publish.verify_tracking",
        lambda *args: (client, run)
    )
    monkeypatch.setattr(
        "src.publish.register_or_reuse",
        lambda *args: Mock(version=1)
    )

    export = Mock(side_effect=[OSError("Export failed"), tmp_path / "releases/1"])
    monkeypatch.setattr("src.publish.export_release", export)

    with pytest.raises(OSError, match="Export failed"):
        publish_run(tmp_path, tmp_path / "releases")

    assert not publication_path.exists()

    result = publish_run(tmp_path, tmp_path / "releases")

    assert json.loads(publication_path.read_text()) == result
    assert export.call_count == 2
