from unittest.mock import Mock

import pytest

from src.prediction import InvalidTextError, predict_category


def test_prediction():
    model = Mock()
    model.predict.return_value = ["source"]

    result = predict_category(model, "  Connection refused  ")

    assert result == "source"
    model.predict.assert_called_once_with(["Connection refused"])


@pytest.mark.parametrize("text", ["", "   ", 123, None, "a" * 1001])
def test_invalid_text(text):
    model = Mock()

    with pytest.raises(InvalidTextError):
        predict_category(model, text)

    model.predict.assert_not_called()


def test_max_text_length():
    model = Mock()
    model.predict.return_value = ["execution"]

    assert predict_category(model, "a" * 1000) == "execution"
    model.predict.assert_called_once_with(["a" * 1000])
