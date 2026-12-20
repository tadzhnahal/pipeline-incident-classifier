SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help

PYTHON_BIN ?= python3.12
PYTHON := .venv/bin/python
AIRFLOW_BIN := $(CURDIR)/.venv-airflow/bin

MODEL ?= candidate
VERSION ?=
RUN_DIR ?= runs/$(MODEL)-$(shell date +%Y%m%d-%H%M%S)

IMAGE := pipeline-incident-classifier
IMAGE_TAG ?= $(shell git rev-parse --short HEAD)
CONTAINER := incident-classifier

MLFLOW_PORT ?= 5000
AIRFLOW_PORT ?= 8080
API_PORT ?= 8000
API_URL := http://127.0.0.1:$(API_PORT)

LOGS ?=
SINCE ?= 15m

export MLFLOW_TRACKING_URI ?= http://127.0.0.1:$(MLFLOW_PORT)
export AIRFLOW_HOME := $(CURDIR)/airflow_home
export AIRFLOW__CORE__DAGS_FOLDER := $(CURDIR)/dags
export AIRFLOW__CORE__LOAD_EXAMPLES := False
export AIRFLOW__API__HOST := 127.0.0.1
export AIRFLOW__API__PORT := $(AIRFLOW_PORT)

.PHONY: help check-python check-model check-version setup setup-airflow \
        test mlflow airflow trigger pipeline api build serve smoke demo monitor stop

help:
	@echo "make setup                  - установка зависимостей"
	@echo "make setup-airflow          - установка Airflow"
	@echo "make test                   - тесты"
	@echo "make mlflow                 - запуск MLflow"
	@echo "make airflow                - запуск Airflow"
	@echo "make trigger MODEL=candidate  - запуск DAG"
	@echo "make pipeline MODEL=candidate - обучение и публикация через CLI"
	@echo "make api VERSION=3          - локальный запуск API"
	@echo "make build                  - сборка Docker-образа"
	@echo "make serve VERSION=3        - запуск контейнера"
	@echo "make smoke VERSION=3        - проверка API"
	@echo "make demo VERSION=3         - демонстрационный ETL"
	@echo "make monitor VERSION=3      - анализ логов"
	@echo "make stop                   - остановка и удаление контейнера"

check-python:
	@actual="$$($(PYTHON_BIN) -c 'import platform; print(platform.python_version())')"; \
	expected="$$(cat .python-version)"; \
	if [[ "$$actual" != "$$expected" ]]; then \
	    echo "Требуется Python $$expected, установлен $$actual"; \
	    exit 1; \
	fi

check-model:
	@case "$(MODEL)" in baseline|candidate|dummy) ;; \
	    *) echo "Неизвестная модель: $(MODEL)"; exit 1 ;; \
	esac

check-version:
	@case "$(VERSION)" in ""|*[!0-9]*) \
	    echo "Укажите номер версии: VERSION=3"; exit 1 ;; \
	esac

setup: check-python
	$(PYTHON_BIN) -m venv .venv
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip check

setup-airflow: check-python
	$(PYTHON_BIN) -m venv .venv-airflow
	.venv-airflow/bin/python -m pip install -r requirements-airflow.txt
	.venv-airflow/bin/python -m pip check

test:
	$(PYTHON) -m pytest -q

mlflow:
	mkdir -p mlruns mlartifacts
	.venv/bin/mlflow server \
	    --backend-store-uri "sqlite:///$(CURDIR)/mlruns/mlflow.db" \
	    --artifacts-destination "$(CURDIR)/mlartifacts" \
	    --serve-artifacts --host 127.0.0.1 --port $(MLFLOW_PORT)

airflow:
	PATH="$(AIRFLOW_BIN):$$PATH" "$(AIRFLOW_BIN)/airflow" standalone

trigger: check-model
	"$(AIRFLOW_BIN)/airflow" dags unpause incident_classifier
	"$(AIRFLOW_BIN)/airflow" dags trigger incident_classifier \
	    --run-id "$(MODEL)-$$(date +%Y%m%d-%H%M%S)" \
	    --conf '{"model":"$(MODEL)"}'

pipeline: check-model
	@curl -fsS "$(MLFLOW_TRACKING_URI)/health" >/dev/null
	@run_dir="$(RUN_DIR)"; \
	$(PYTHON) -m src.prepare --run-dir "$$run_dir"; \
	$(PYTHON) -m src.train --run-dir "$$run_dir" --model "$(MODEL)"; \
	$(PYTHON) -m src.evaluate --run-dir "$$run_dir" --dataset eval; \
	$(PYTHON) -m src.track --run-dir "$$run_dir" --dataset eval; \
	$(PYTHON) -m src.validate --run-dir "$$run_dir"; \
	$(PYTHON) -m src.publish --run-dir "$$run_dir"

api: check-version
	MODEL_RELEASE_DIR="releases/$(VERSION)" \
	    $(PYTHON) -m uvicorn src.api:app \
	    --host 127.0.0.1 --port $(API_PORT) --no-access-log

build:
	@test -z "$$(git status --porcelain)" || \
	    { echo "Сначала закоммитьте изменения"; exit 1; }
	docker build \
	    --label "org.opencontainers.image.revision=$$(git rev-parse HEAD)" \
	    -t "$(IMAGE):$(IMAGE_TAG)" .

serve: check-version
	@test -f "releases/$(VERSION)/release.json" || \
	    { echo "Версия модели не найдена"; exit 1; }
	docker run -d --name "$(CONTAINER)" \
	    --cpus=1 --memory=1g --memory-swap=1g \
	    -p 127.0.0.1:$(API_PORT):8000 \
	    -v "$(CURDIR)/releases/$(VERSION):/release:ro,Z" \
	    "$(IMAGE):$(IMAGE_TAG)"
	@for attempt in $$(seq 1 30); do \
	    if curl -fsS --max-time 2 "$(API_URL)/health" >/dev/null 2>&1; then \
	        echo "API готов"; exit 0; \
	    fi; \
	    sleep 1; \
	done; \
	docker logs --tail 30 "$(CONTAINER)"; \
	exit 1

smoke: check-version
	$(PYTHON) tests/smoke.py --url "$(API_URL)" --version "$(VERSION)"

demo: check-version
	$(PYTHON) examples/etl_demo.py \
	    --run-dir "runs/etl-demo-$$(date +%Y%m%d-%H%M%S)" \
	    --url "$(API_URL)" --version "$(VERSION)"

monitor: check-version
	@directory="runs/monitor-v$(VERSION)-$$(date +%Y%m%d-%H%M%S)"; \
	mkdir -p "$$directory"; \
	if [[ -n "$(LOGS)" ]]; then \
	    cp "$(LOGS)" "$$directory/requests.jsonl"; \
	else \
	    docker logs --since "$(SINCE)" "$(CONTAINER)" \
	        > "$$directory/requests.jsonl" \
	        2> "$$directory/server.stderr.log"; \
	fi; \
	$(PYTHON) -m src.monitor \
	    --logs "$$directory/requests.jsonl" \
	    --version "$(VERSION)" \
	    --output "$$directory/monitoring.json"

stop:
	docker stop "$(CONTAINER)"
	docker rm "$(CONTAINER)"
