import argparse
import json
from pathlib import Path

import httpx
import pandas as pd


def validate_orders(orders):
    if orders.empty or orders.isna().any().any():
        raise ValueError("В данных заказов обнаружены пропуски")

    if orders["order_id"].duplicated().any():
        raise ValueError("Обнаружены дубли идентификаторов заказов")

    if (orders["quantity"] <= 0).any():
        raise ValueError("Количество товара должно быть положительным")


def transform_orders(orders, batch_size):
    batches = []

    for start in range(0, len(orders), batch_size):
        batch = orders.iloc[start:start + batch_size].copy()
        batch["revenue"] = batch["quantity"] * batch["price"]
        batches.append(batch)

    return pd.concat(batches).groupby("product", as_index=False).agg(
        quantity=("quantity", "sum"),
        revenue=("revenue", "sum")
    )


def run_etl(source, destination, batch_size):
    try:
        stage = "source"
        operation = "Чтение данных из исходного CSV"
        orders = pd.read_csv(source)

        stage = "data_quality"
        operation = "Проверка качества данных заказов"
        validate_orders(orders)

        stage = "execution"
        operation = "Выполнение пакетной обработки заказов"
        result = transform_orders(orders, batch_size)

        stage = "storage"
        operation = "Запись результата в целевое хранилище"
        result.to_csv(destination, index=False)

    except Exception as exc:
        detail = exc.strerror if isinstance(exc, OSError) else str(exc)

        return {
            "stage": stage,
            "text": f"{operation}: {type(exc).__name__}: {detail}"
        }

    return None


def run_demo(run_dir, url, version):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)

    orders = pd.DataFrame({
        "order_id": [1, 2, 3, 4],
        "product": ["keyboard", "mouse", "keyboard", "mouse"],
        "quantity": [2, 1, 1, 3],
        "price": [1000, 300, 1000, 300]
    })

    results = []

    with httpx.Client(base_url=url, timeout=15, trust_env=False) as client:
        response = client.get("/version")
        response.raise_for_status()

        if response.json()["model_version"] != version:
            raise ValueError("Запущена другая версия модели")

        for scenario in ["success", "source", "data_quality", "execution", "storage"]:
            directory = run_dir / scenario
            directory.mkdir()

            source = directory / "orders.csv"
            destination = directory / "report.csv"

            data = orders.copy()

            if scenario == "data_quality":
                data.loc[1, "order_id"] = data.loc[0, "order_id"]

            if scenario != "source":
                data.to_csv(source, index=False)

            if scenario == "storage":
                destination.mkdir()

            batch_size = 0 if scenario == "execution" else 2

            incident = run_etl(source, destination, batch_size)

            if incident is None:
                if scenario != "success":
                    raise RuntimeError("Ожидаемый сбой не произошёл")

                results.append({
                    "scenario": scenario,
                    "status": "success"
                })

                print("success: данные обработаны")
                continue

            if incident["stage"] != scenario:
                raise RuntimeError("Сбой произошёл на неожиданном этапе")

            response = client.post("/predict", json={
                "text": incident["text"]
            })
            response.raise_for_status()
            prediction = response.json()

            correct = prediction["category"] == incident["stage"]

            results.append({
                "scenario": scenario,
                "status": "failed",
                "incident": incident["text"],
                "expected_category": incident["stage"],
                "predicted_category": prediction["category"],
                "model_version": prediction["model_version"],
                "request_id": prediction["request_id"],
                "correct": correct
            })

            print(f"{scenario}: {incident['text']}")
            print(f"Предсказание: {prediction['category']}, совпадение: {correct}")

    (run_dir / "results.json").write_text(
        json.dumps(results, indent=4, ensure_ascii=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--version", required=True)
    args = parser.parse_args()

    run_demo(args.run_dir, args.url, args.version)
