from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src.data import LABELS
from src.prediction import InvalidTextError, predict_category


def evaluate_cases(model, cases):
    results = []

    for case in cases:
        prediction = None
        error = None

        try:
            prediction = predict_category(model, case["input"]["text"])

            if prediction not in LABELS:
                raise ValueError("Unknown category")

            status = 200
        except InvalidTextError:
            status = 422
            error = "InvalidTextError"
        except Exception as exc:
            status = 500
            prediction = None
            error = type(exc).__name__

        correct = status == case["expected_status"] and prediction == case["expected_category"]

        results.append({
            "case_id": case["case_id"],
            "case_type": case["case_type"],
            "expected_category": case["expected_category"],
            "predicted_category": prediction,
            "expected_status": case["expected_status"],
            "actual_status": status,
            "correct": correct,
            "error": error
        })

    valid = [row for row in results if row["expected_status"] == 200]
    invalid = [row for row in results if row["expected_status"] == 422]

    if not valid:
        raise ValueError("No valid cases to evaluate")

    expected = [row["expected_category"] for row in valid]
    predicted = [row["predicted_category"] or "__error__" for row in valid]

    matrix_labels = LABELS.copy()

    if "__error__" in predicted:
        matrix_labels.append("__error__")

    metrics = {
        "macro_f1": f1_score(expected, predicted, labels=LABELS, average="macro", zero_division=0),
        "accuracy": accuracy_score(expected, predicted),
        "valid_count": len(valid),
        "valid_processed": sum(row["actual_status"] == 200 for row in valid),
        "invalid_count": len(invalid),
        "invalid_passed": sum(row["correct"] for row in invalid),
        "classification_report": classification_report(
            expected, predicted, labels=LABELS, output_dict=True, zero_division=0),
        "confusion_matrix": {
            "labels": matrix_labels,
            "values": confusion_matrix(expected, predicted, labels=matrix_labels).tolist()
        }
    }

    return metrics, results
