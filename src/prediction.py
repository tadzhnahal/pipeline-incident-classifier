MAX_TEXT_LENGTH = 1000


class InvalidTextError(ValueError):
    pass


def validate_text(text):
    if not isinstance(text, str):
        raise InvalidTextError("Text must be a string")

    if len(text) > MAX_TEXT_LENGTH:
        raise InvalidTextError("Text is too long")

    text = text.strip()

    if not text:
        raise InvalidTextError("Text is empty")

    return text


def predict_category(model, text):
    text = validate_text(text)
    return str(model.predict([text])[0])
