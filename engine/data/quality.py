"""Conservative quality checks and heuristic scoring for Russian SFT examples."""
from __future__ import annotations

import re
from collections import Counter

CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)
PLACEHOLDER_RE = re.compile(r"\[(?:имя|ответ|вставьте|placeholder)[^\]]*\]", re.IGNORECASE)
MATH_ONLY_RE = re.compile(r"[\d\s.,()+*/=×÷:%\-]+")
LATIN_TOKEN_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_+#.-]{0,20}[.!?]?$")
INCOMPLETE_END_RE = re.compile(r"(?:[,;:]|—|–|\.{2,}|[([{«„])\s*$")

BOILERPLATE_PATTERNS = (
    (re.compile(r"надеюсь,? (?:это|этот ответ|что)", re.I), "generic_closing"),
    (re.compile(r"с удовольствием помогу", re.I), "generic_opening"),
    (re.compile(r"вопрос касается", re.I), "meta_filler"),
    (re.compile(r"исходя из общей логики", re.I), "unsupported_speculation"),
    (re.compile(r"можно предположить", re.I), "unsupported_speculation"),
    (re.compile(r"точный ответ .*?можно найти только", re.I), "evasive_answer"),
    (re.compile(r"я не имею доступа к реальному времени", re.I), "stale_capability_claim"),
)
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
WORD_RE = re.compile(r"[А-Яа-яЁёA-Za-z0-9]+")
LIST_LINE_RE = re.compile(r"(?m)^\s*(?:\d+[.)]|[-*•])\s+")


def normalize(text: str) -> str:
    text = text.casefold().replace("ё", "е")
    return " ".join(re.findall(r"[а-яa-z0-9]+", text))


def text_rejection_reason(text: str, min_chars: int = 2,
                          max_chars: int = 1800) -> str | None:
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
    if re.search(r"(.)\1{9,}", value):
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


def score_conversation(messages: list[dict]) -> tuple[int, list[str]]:
    """Return a heuristic 0..100 score and review flags; never claims fact-checking."""
    answers = [m.get("content", "").strip() for m in messages
               if isinstance(m, dict) and m.get("role") == "assistant"
               and isinstance(m.get("content"), str)]
    prompts = [m.get("content", "").strip() for m in messages
               if isinstance(m, dict) and m.get("role") == "user"
               and isinstance(m.get("content"), str)]
    if not answers or not prompts:
        return 0, ["missing_prompt_or_answer"]

    score = 100
    flags: list[str] = []
    answer = "\n".join(answers)
    prompt = "\n".join(prompts)
    lower = answer.casefold()

    for pattern, flag in BOILERPLATE_PATTERNS:
        if pattern.search(answer):
            flags.append(flag)
    if flags:
        score -= min(35, 12 * len(set(flags)))

    sentences = [s.strip() for s in SENTENCE_RE.split(answer) if len(s.strip()) >= 25]
    normalized_sentences = [normalize(s) for s in sentences]
    repeated = [text for text, count in Counter(normalized_sentences).items()
                if text and count > 1]
    if repeated:
        flags.append("repeated_sentences")
        score -= 20

    prompt_words = set(normalize(prompt).split())
    answer_words = set(normalize(answer).split())
    if len(prompt_words) >= 4 and len(answer_words) >= 12:
        overlap = len(prompt_words & answer_words) / max(1, len(prompt_words))
        if overlap < 0.08:
            flags.append("low_prompt_overlap")
            score -= 8

    if len(answer) > 1600 and len(answer) > max(len(prompt), 1) * 7:
        flags.append("disproportionately_long")
        score -= 18
    elif len(answer) > 2400:
        flags.append("very_long_answer")
        score -= 12

    list_items = len(LIST_LINE_RE.findall(answer))
    if list_items >= 5 and len(answer) > 1000:
        flags.append("overformatted_list")
        score -= 8

    answer_words_count = len(WORD_RE.findall(answer))
    is_numeric_answer = bool(MATH_ONLY_RE.fullmatch(answer.strip())) and any(
        char.isdigit() for char in answer
    )
    if answer_words_count < 3 and not is_numeric_answer:
        flags.append("low_information_answer")
        score -= 25

    if answer.rstrip().endswith((",", ":", ";", "—", "–", "...", "…", "(", "[", "{")):
        flags.append("unfinished_answer")
        score -= 30

    return max(0, min(100, score)), sorted(set(flags))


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
