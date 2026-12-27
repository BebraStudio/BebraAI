"""Conservative quality checks for Russian SFT examples."""
from __future__ import annotations

import re

CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
URL_RE = re.compile(r"https?://|www\\.", re.IGNORECASE)
PLACEHOLDER_RE = re.compile(r"\\[(?:имя|ответ|вставьте|placeholder)[^\\]]*\\]", re.IGNORECASE)
MATH_ONLY_RE = re.compile(r"[\\d\\s.,()+*/=×÷:%\\-]+")
LATIN_TOKEN_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_+#.-]{0,20}[.!?]?$")
INCOMPLETE_END_RE = re.compile(r"(?:[,;:]|—|–|\\.{3}|\\.{2}|[([{«„])\\s*$")


def normalize(text: str) -> str:
    text = text.casefold().replace("ё", "е")
    return " ".join(re.findall(r"[а-яa-z0-9]+", text))


def text_rejection_reason(text: str, min_chars: int = 2,
                          max_chars: int = 1800) -> str | None:
    """Return a precise rejection code, or None when text passes basic checks."""
    if not isinstance(text, str):
        return "not_a_string"
    value = text.strip()
    if len(value) < min_chars:
        return "too_short"
    if len(value) > max_chars:
        return "too_long"
    if URL_RE.search(value):
        return "contains_url"
    if PLACEHOLDER_RE.search(value):
        return "contains_placeholder"
    if re.search(r"(.)\\1{9,}", value):
        return "repeated_character_run"
    letters = [char for char in value if char.isalpha()]
    if not letters:
        if bool(MATH_ONLY_RE.fullmatch(value)) and any(char.isdigit() for char in value):
            return None
        return "no_letters_or_digits"

    cyrillic = sum(1 for char in letters if CYRILLIC_RE.fullmatch(char))
    if cyrillic / len(letters) >= 0.45:
        return None

    if LATIN_TOKEN_RE.fullmatch(value):
        return None

    words = re.findall(r"[A-Za-zА-Яа-яЁё0-9_+#.-]+", value)
    has_russian_word = any(CYRILLIC_RE.search(word) for word in words)
    latin_words = [word for word in words if re.search(r"[A-Za-z]", word)]
    if has_russian_word and latin_words and len(latin_words) <= 8:
        if all(len(word) <= 24 for word in latin_words):
            return None
        return "latin_token_too_long"

    return "insufficient_cyrillic"


def is_reasonable_text(text: str, min_chars: int = 2, max_chars: int = 1800) -> bool:
    return text_rejection_reason(text, min_chars, max_chars) is None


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
        reason = text_rejection_reason(content, min_chars=2, max_chars=1800)
        if reason:
            return False, f"bad_{expected_role}_text:{reason}"
        if expected_role == "assistant" and INCOMPLETE_END_RE.search(content.rstrip()):
            return False, "incomplete_assistant_ending"
    for index in range(0, len(messages), 2):
        if normalize(messages[index]["content"]) == normalize(messages[index + 1]["content"]):
            return False, "identical_prompt_and_answer"
    return True, "ok"
