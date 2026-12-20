import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median


MIN_REQUESTS = 100
MIN_SUCCESSFUL = 20
MAX_P95_MS = 200
MAX_SERVER_ERROR_RATE = 0.01


def summarize_logs(logs, version):
    requests = [
        row for row in logs
        if row["endpoint"] == "/predict"
        and row["model_version"] == version
    ]

    statuses = Counter(row["status"] for row in requests)
    total = len(requests)

    client_errors = sum(
        count for status, count in statuses.items()
        if 400 <= status < 500
    )

    server_errors = sum(
        count for status, count in statuses.items()
        if 500 <= status < 600
    )

    durations = sorted(
        row["duration_ms"] for row in requests
        if row["status"] == 200
    )

    if any(not math.isfinite(value) or value < 0 for value in durations):
        raise ValueError("Некорректная длительность запроса")

    p50 = median(durations) if durations else None
    p95 = durations[math.ceil(len(durations) * 0.95) - 1] if durations else None

    error_rate = server_errors / total if total else None

    checks = {
        "p95_latency": p95 <= MAX_P95_MS
        if len(durations) >= MIN_SUCCESSFUL else None,

        "server_error_rate": error_rate <= MAX_SERVER_ERROR_RATE
        if total >= MIN_REQUESTS else None
    }

    failed = [name for name, passed in checks.items() if passed is False]

    if failed:
        status = "ALERT"
    elif None in checks.values():
        status = "INSUFFICIENT_DATA"
    else:
        status = "OK"

    return {
        "model_version": version,
        "status": status,
        "total_requests": total,
        "successful_requests": len(durations),
        "client_errors": client_errors,
        "server_errors": server_errors,
        "server_error_rate": error_rate,
        "status_codes": dict(statuses),
        "latency_ms": {
            "p50": p50,
            "p95": p95,
            "max": max(durations) if durations else None
        },
        "thresholds": {
            "min_requests": MIN_REQUESTS,
            "min_successful": MIN_SUCCESSFUL,
            "max_p95_ms": MAX_P95_MS,
            "max_server_error_rate": MAX_SERVER_ERROR_RATE
        },
        "checks": checks,
        "failed_checks": failed
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    try:
        logs = [
            json.loads(line)
            for line in Path(args.logs).read_text().splitlines()
            if line.strip()
        ]

        report = summarize_logs(logs, args.version)

        content = json.dumps(report, indent=4, ensure_ascii=False)

        Path(args.output).write_text(content + "\n")
        print(content)

    except (OSError, ValueError, KeyError, TypeError) as exc:
        print("Ошибка анализа логов:", exc)
        return 1

    return 0 if report["status"] == "OK" else 1


if __name__ == "__main__":
    raise SystemExit(main())
