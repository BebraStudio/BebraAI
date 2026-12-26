"""Conservative quality checks for Russian starter SFT examples."""
from __future__ import annotations

import re

CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
URL_RE = re.compile(r"https?://|www\\.", re.IGNORECASE)
PLACEHOLDER_RE = re.compile(r"\\[(?:имя|ответ|вставьте|placeholder)[^\\]]*\\]", re.IGNORECASE)


def normalize(text: str) -> str:
    text = text.casefold().replace("ё", "е")
    return " ".join(re.findall(r"[а-яa-z0-9]+", text))


def is_reasonable_text(text: str, min_chars: int = 2, max_chars: int = 1800) -> bool:
    value = text.strip()
    if not min_chars <= len(value) <= max_chars:
        return False
    if URL_RE.search(value) or PLACEHOLDER_RE.search(value):
        return False
    if re.search(r"(.)\\1{9,}", value):
        return False
    letters = [char for char in value if char.isalpha()]
    if not letters:
        return False
    cyrillic = sum(1 for char in letters if CYRILLIC_RE.fullmatch(char))
    return cyrillic / len(letters) >= 0.45


def validate_record(record: dict) -> tuple[bool, str]:
    if not isinstance(record, dict):
        return False, "record_not_object"
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) < 2 or len(messages) > 12 or len(messages) % 2:
        return False, "expected_2_to_12_alternating_messages"
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            return False, "message_not_object"
        expected_role = "user" if index % 2 == 0 else "assistant"
        if message.get("role") != expected_role:
            return False, "invalid_message_roles"
        content = message.get("content", "")
        maximum = 500 if expected_role == "user" else 1800
        if not isinstance(content, str) or not is_reasonable_text(content, min_chars=2, max_chars=maximum):
            return False, "bad_user_text" if expected_role == "user" else "bad_assistant_text"
    return True, "ok"
