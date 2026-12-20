import argparse

import httpx


def smoke_test(url, version):
    with httpx.Client(base_url=url, timeout=15, trust_env=False) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"
        print("Health: OK")

        response = client.get("/version")
        assert response.status_code == 200
        assert response.json()["model_version"] == version
        print("Model version:", version)

        cases = [
            ("Объектное хранилище возвращает HTTP 503 на запрос сохранения выходного файла.", 200),
            ("", 422),
            ("   ", 422),
            (123, 422),
            ("a" * 1001, 422),
            ("a" * 20000, 413)
        ]

        for text, expected_status in cases:
            response = client.post("/predict", json={"text": text})

            assert response.status_code == expected_status
            result = response.json()
            assert result["request_id"] == response.headers["X-Request-ID"]

            if expected_status == 200:
                assert result["category"] == "storage"
                assert result["model_version"] == version

            print(f"HTTP {expected_status}: OK")

        response = client.post("/predict", content="{broken json", headers={
            "Content-Type": "application/json"
        })

        assert response.status_code == 422
        print("Invalid JSON: OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--version", required=True)
    args = parser.parse_args()

    smoke_test(args.url, args.version)
    print("Smoke test passed")
