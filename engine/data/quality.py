"""Conservative quality checks for generated Russian starter examples."""
from __future__ import annotations

import re

CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)
PLACEHOLDER_RE = re.compile(r"\[(?:имя|ответ|вставьте|placeholder)[^\]]*\]", re.IGNORECASE)


def normalize(text: str) -> str:
    text = text.casefold().replace("ё", "е")
    return " ".join(re.findall(r"[а-яa-z0-9]+", text))


def is_reasonable_text(text: str, min_chars: int = 2, max_chars: int = 1800) -> bool:
    value = text.strip()
    if not min_chars <= len(value) <= max_chars:
        return False
    if URL_RE.search(value) or PLACEHOLDER_RE.search(value):
        return False
    if re.search(r"(.)\1{9,}", value):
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
    if not isinstance(messages, list) or len(messages) != 2:
        return False, "expected_one_user_and_one_assistant_message"
    if messages[0].get("role") != "user" or messages[1].get("role") != "assistant":
        return False, "invalid_message_roles"
    prompt = messages[0].get("content", "")
    answer = messages[1].get("content", "")
    if not isinstance(prompt, str) or not is_reasonable_text(prompt, min_chars=2, max_chars=500):
        return False, "bad_user_text"
    if not isinstance(answer, str) or not is_reasonable_text(answer, min_chars=2, max_chars=1800):
        return False, "bad_assistant_text"
    if normalize(prompt) == normalize(answer):
        return False, "identical_prompt_and_answer"
    return True, "ok"
