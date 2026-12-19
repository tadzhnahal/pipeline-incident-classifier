import hashlib
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from airflow.sdk import DAG, Param, get_current_context, task

PROJECT_DIR = Path(__file__).resolve().parents[1]
ML_PYTHON = PROJECT_DIR / ".venv/bin/python"


def run_stage(module, run_dir, *args):
    command = [str(ML_PYTHON), "-m", f"src.{module}", "--run-dir", run_dir, *args]

    result = subprocess.run(command, cwd=PROJECT_DIR, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)

    print(result.stdout)
    result.check_returncode()

    return run_dir


with DAG(
    dag_id="incident_classifier",
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 0},
    params={"model": Param("candidate", type="string", enum=["baseline", "candidate", "dummy"])}
) as dag:

    @task
    def prepare():
        context = get_current_context()
        run_id = context["dag_run"].run_id
        model = context["params"]["model"]

        key = hashlib.sha256(run_id.encode()).hexdigest()[:16]
        run_dir = f"runs/airflow-{model}-{key}"

        return run_stage("prepare", run_dir)

    @task
    def train(run_dir):
        model = get_current_context()["params"]["model"]
        return run_stage("train", run_dir, "--model", model)

    @task
    def evaluate(run_dir):
        return run_stage("evaluate", run_dir, "--dataset", "eval")

    @task
    def track(run_dir):
        return run_stage("track", run_dir, "--dataset", "eval")

    @task
    def validate(run_dir):
        return run_stage("validate", run_dir)

    @task
    def publish(run_dir):
        return run_stage("publish", run_dir)

    publish(validate(track(evaluate(train(prepare())))))
