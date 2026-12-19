import math


def check_quality(metrics, gate):
    score = metrics.get("macro_f1")
    valid_score = type(score) in (int, float) and math.isfinite(score) and 0 <= score <= 1

    invalid_passed = metrics.get("invalid_passed")

    checks = {
        "dataset": metrics.get("dataset") == "eval",
        "eval_hash": metrics.get("dataset_sha256") == gate["eval_sha256"],
        "macro_f1": valid_score and score >= gate["min_macro_f1"],
        "valid_count": metrics.get("valid_count") == gate["expected_valid_cases"],
        "valid_processed": metrics.get("valid_processed") == gate["expected_valid_cases"],
        "invalid_count": metrics.get("invalid_count") == gate["expected_invalid_cases"],
        "invalid_passed": type(invalid_passed) is int and
        gate["required_invalid_passes"] <= invalid_passed <= gate["expected_invalid_cases"]
    }

    failed = [name for name, passed in checks.items() if not passed]

    return {
        "status": "FAIL" if failed else "PASS",
        "macro_f1": score if valid_score else None,
        "min_macro_f1": gate["min_macro_f1"],
        "checks": checks,
        "failed_checks": failed
    }
