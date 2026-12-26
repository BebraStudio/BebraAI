"""Conservative quality checks for Russian SFT examples."""
from __future__ import annotations

import re

CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)
PLACEHOLDER_RE = re.compile(r"\[(?:имя|ответ|вставьте|placeholder)[^\]]*\]", re.IGNORECASE)
MATH_ONLY_RE = re.compile(r"[\d\s.,()+*/=×÷:%\-]+")
LATIN_TOKEN_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_+#.-]{0,20}[.!?]?$")


def normalize(text: str) -> str:
    text = text.casefold().replace("ё", "е")
    return " ".join(re.findall(r"[а-яa-z0-9]+", text))


def is_reasonable_text(text: str, min_chars: int = 2, max_chars: int = 1800) -> bool:
    if not isinstance(text, str):
        return False
    value = text.strip()
    if not min_chars <= len(value) <= max_chars:
        return False
    if URL_RE.search(value) or PLACEHOLDER_RE.search(value):
        return False
    if re.search(r"(.)\1{9,}", value):
        return False
    letters = [char for char in value if char.isalpha()]
    if not letters:
        return bool(MATH_ONLY_RE.fullmatch(value)) and any(char.isdigit() for char in value)

    cyrillic = sum(1 for char in letters if CYRILLIC_RE.fullmatch(char))
    if cyrillic / len(letters) >= 0.45:
        return True

    # Short standalone technical names (for example, "Python.") are valid
    # answers in an otherwise Russian conversation.
    if LATIN_TOKEN_RE.fullmatch(value):
        return True

    # Allow short lists of product/library names when the sentence itself
    # contains at least one Russian word; do not allow English sentences.
    words = re.findall(r"[A-Za-zА-Яа-яЁё0-9_+#.-]+", value)
    has_russian_word = any(CYRILLIC_RE.search(word) for word in words)
    latin_words = [word for word in words if re.search(r"[A-Za-z]", word)]
    if has_russian_word and latin_words and len(latin_words) <= 8:
        return all(len(word) <= 24 for word in latin_words)

    return False


def validate_record(record: dict) -> tuple[bool, str]:
    if not isinstance(record, dict):
        return False, "record_not_object"
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) < 2 or len(messages) > 12 or len(messages) % 2:
        return False, "invalid_message_count"
    for index, message in enumerate(messages):
        expected_role = "user" if index % 2 == 0 else "assistant"
        if not isinstance(message, dict) or message.get("role") != expected_role:
            return False, "invalid_message_roles"
        content = message.get("content")
        if not is_reasonable_text(content, min_chars=2, max_chars=1800):
            return False, "bad_message_text"
    for index in range(0, len(messages), 2):
        if normalize(messages[index]["content"]) == normalize(messages[index + 1]["content"]):
            return False, "identical_prompt_and_answer"
    return True, "ok"
