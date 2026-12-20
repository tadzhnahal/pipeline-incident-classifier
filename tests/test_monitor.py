import pytest

from src.monitor import summarize_logs


def make_logs(count, status=200, duration=10, version="3", endpoint="/predict"):
    return [
        {
            "endpoint": endpoint,
            "model_version": version,
            "status": status,
            "duration_ms": duration
        }
        for _ in range(count)
    ]


def test_monitor_ok():
    logs = make_logs(80) + make_logs(20, status=422)
    report = summarize_logs(logs, "3")

    assert report["status"] == "OK"
    assert report["total_requests"] == 100
    assert report["successful_requests"] == 80
    assert report["client_errors"] == 20
    assert report["server_errors"] == 0


@pytest.mark.parametrize("duration, expected", [
    (200, "OK"),
    (201, "ALERT")
])
def test_latency_threshold(duration, expected):
    report = summarize_logs(make_logs(100, duration=duration), "3")

    assert report["status"] == expected


@pytest.mark.parametrize("errors, expected", [
    (1, "OK"),
    (2, "ALERT")
])
def test_error_threshold(errors, expected):
    logs = make_logs(100 - errors) + make_logs(errors, status=500)
    report = summarize_logs(logs, "3")

    assert report["status"] == expected


def test_insufficient_data():
    report = summarize_logs(make_logs(10), "3")

    assert report["status"] == "INSUFFICIENT_DATA"


def test_version_filter():
    logs = make_logs(100)
    logs += make_logs(20, status=500, version="1")
    logs += make_logs(20, endpoint="/health")

    report = summarize_logs(logs, "3")

    assert report["total_requests"] == 100
    assert report["status"] == "OK"


def test_invalid_duration():
    with pytest.raises(ValueError):
        summarize_logs(make_logs(100, duration=-1), "3")
