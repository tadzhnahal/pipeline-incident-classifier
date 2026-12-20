import json
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from src.api import app


@pytest.fixture
def model():
    model = Mock()
    model.predict.return_value = ["source"]
    return model


@pytest.fixture
def client(monkeypatch, model):
    release = {
        "registry_model_name": "pipeline-incident-classifier",
        "registry_version": "3",
        "git_commit": "test-commit",
        "mlflow_run_id": "test-run"
    }

    monkeypatch.setenv("MODEL_RELEASE_DIR", "releases/test")
    monkeypatch.setattr("src.api.read_release", lambda path: release)
    monkeypatch.setattr("src.api.mlflow.sklearn.load_model", lambda path: model)

    with TestClient(app) as client:
        yield client


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_version(client):
    response = client.get("/version")

    assert response.status_code == 200
    assert response.json()["model_version"] == "3"
    assert response.json()["mlflow_run_id"] == "test-run"


def test_prediction(client, model):
    response = client.post("/predict", json={"text": "  Connection refused  "})

    assert response.status_code == 200
    assert response.json()["category"] == "source"
    assert response.json()["model_version"] == "3"
    assert response.json()["request_id"] == response.headers["X-Request-ID"]

    model.predict.assert_called_once_with(["Connection refused"])


@pytest.mark.parametrize("data", [
    {"text": ""},
    {"text": "   "},
    {"text": 123},
    {"text": None},
    {"text": "a" * 1001},
    {}
])
def test_invalid_request(client, model, data):
    response = client.post("/predict", json=data)

    assert response.status_code == 422
    assert response.json()["request_id"] == response.headers["X-Request-ID"]

    model.predict.assert_not_called()


def test_invalid_json(client, model):
    response = client.post("/predict", content="{broken json", headers={
        "Content-Type": "application/json"
    })

    assert response.status_code == 422
    model.predict.assert_not_called()


def test_body_limit(client, model):
    response = client.post("/predict", json={"text": "a" * 20000})

    assert response.status_code == 413
    model.predict.assert_not_called()


def test_model_error(client, model, capsys):
    model.predict.side_effect = RuntimeError("internal information")

    response = client.post("/predict", json={"text": "Test incident"})
    log = json.loads(capsys.readouterr().out.strip())

    assert response.status_code == 500
    assert log["exception_type"] == "RuntimeError"
    assert log["request_id"] == response.json()["request_id"]
    assert log["error"] == "Ошибка при выполнении классификации"
    assert "internal information" not in response.text


def test_request_log(client, capsys):
    response = client.post("/predict", json={"text": "Test incident"})
    output = capsys.readouterr().out
    log = json.loads(output.strip())

    assert log["request_id"] == response.json()["request_id"]
    assert log["model_version"] == "3"
    assert log["status"] == 200
    assert log["category"] == "source"
    assert log["duration_ms"] >= 0
    assert "Test incident" not in output


def test_openapi_responses():
    responses = app.openapi()["paths"]["/predict"]["post"]["responses"]

    for status in ["413", "422", "500"]:
        schema = responses[status]["content"]["application/json"]["schema"]
        assert schema["$ref"].endswith("/ErrorResponse")
