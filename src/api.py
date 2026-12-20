import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

import mlflow.sklearn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StrictStr

from src.data import LABELS
from src.prediction import MAX_TEXT_LENGTH, InvalidTextError, predict_category
from src.run import read_release


@asynccontextmanager
async def lifespan(app):
    release_dir = Path(os.environ["MODEL_RELEASE_DIR"])
    app.state.release = read_release(release_dir)
    app.state.model = mlflow.sklearn.load_model(str(release_dir / "model"))
    yield


MAX_BODY_BYTES = 16 * 1024


class BodyLimit:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return

        request = Request(scope)
        body = bytearray()

        while True:
            message = await receive()

            if message["type"] == "http.disconnect":
                return

            chunk = message.get("body", b"")
            request.state.body_bytes = len(body) + len(chunk)

            if request.state.body_bytes > MAX_BODY_BYTES:
                response = error_response(request, 413, "Размер запроса превышает 16 КБ")
                await response(scope, receive, send)
                return

            body.extend(chunk)

            if not message.get("more_body", False):
                break

        delivered = False

        async def read_body():
            nonlocal delivered

            if delivered:
                return await receive()

            delivered = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, read_body, send)


app = FastAPI(title="Pipeline Incident Classifier", lifespan=lifespan)
app.add_middleware(BodyLimit)


class PredictionRequest(BaseModel):
    text: StrictStr = Field(min_length=1, max_length=MAX_TEXT_LENGTH)


class PredictionResponse(BaseModel):
    category: str
    model_version: str
    request_id: str


class HealthResponse(BaseModel):
    status: str


class VersionResponse(BaseModel):
    model: str
    model_version: str
    git_commit: str
    mlflow_run_id: str


class ErrorResponse(BaseModel):
    detail: str
    request_id: str


@app.middleware("http")
async def log_request(request, call_next):
    started = time.perf_counter()

    request.state.request_id = uuid4().hex
    request.state.input_length = None
    request.state.body_bytes = None
    request.state.category = None
    request.state.error = None
    request.state.exception_type = None

    response = await call_next(request)
    response.headers["X-Request-ID"] = request.state.request_id

    endpoint = request.url.path
    if endpoint not in ["/health", "/version", "/predict"]:
        endpoint = "other"

    log = {
        "request_id": request.state.request_id,
        "endpoint": endpoint,
        "model_version": app.state.release["registry_version"],
        "status": response.status_code,
        "duration_ms": round((time.perf_counter() - started) * 1000, 2),
        "input_length": request.state.input_length,
        "body_bytes": request.state.body_bytes,
        "category": request.state.category,
        "error": request.state.error,
        "exception_type": request.state.exception_type
    }

    print(json.dumps(log, ensure_ascii=False), flush=True)
    return response


def error_response(request, status, detail):
    request.state.error = detail

    return JSONResponse(status_code=status, content={
        "detail": detail,
        "request_id": request.state.request_id
    })


@app.exception_handler(RequestValidationError)
async def invalid_request(request, exc):
    body = exc.body

    if isinstance(body, dict) and isinstance(body.get("text"), str):
        request.state.input_length = len(body["text"])

    messages = {
        "missing": "Не указано поле text",
        "string_type": "Описание должно быть строкой",
        "string_too_short": "Описание не должно быть пустым",
        "string_too_long": f"Длина описания превышает {MAX_TEXT_LENGTH} символов",
        "json_invalid": "Некорректный формат JSON"
    }

    error_type = exc.errors()[0]["type"]
    detail = messages.get(error_type, "Некорректный формат запроса")

    return error_response(request, 422, detail)


@app.get("/health", response_model=HealthResponse)
def health():
    return {"status": "ok"}


@app.get("/version", response_model=VersionResponse)
def version():
    release = app.state.release

    return {
        "model": release["registry_model_name"],
        "model_version": release["registry_version"],
        "git_commit": release["git_commit"],
        "mlflow_run_id": release["mlflow_run_id"]
    }


@app.post("/predict", response_model=PredictionResponse, responses={
    413: {"model": ErrorResponse, "description": "Превышен размер запроса"},
    422: {"model": ErrorResponse, "description": "Некорректный ввод"},
    500: {"model": ErrorResponse, "description": "Ошибка классификации"}
})
def predict(data: PredictionRequest, request: Request):
    request.state.input_length = len(data.text)

    try:
        category = predict_category(app.state.model, data.text)

    except InvalidTextError:
        return error_response(request, 422, "Описание не должно быть пустым или состоять только из пробелов")

    except Exception as exc:
        request.state.exception_type = type(exc).__name__
        return error_response(request, 500, "Ошибка при выполнении классификации")

    if category not in LABELS:
        return error_response(request, 500, "Модель вернула неизвестную категорию")

    request.state.category = category

    return {
        "category": category,
        "model_version": app.state.release["registry_version"],
        "request_id": request.state.request_id
    }
