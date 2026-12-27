"""Generate, validate, deduplicate and split Russian SFT conversations with Ollama."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

from engine.data.quality import normalize, validate_record

CATEGORIES = {
    "greetings": "Приветствия, знакомство и естественный повседневный разговор",
    "computers": "Компьютеры, Windows, комплектующие и основы информатики",
    "programming": "Программирование, алгоритмы и отладка кода",
    "science": "Научные объяснения: физика, химия, биология и астрономия",
    "math": "Математика: задачи, вычисления и объяснение решений",
    "language": "Русский язык, грамматика, орфография и значение слов",
    "logic": "Логические задачи, критическое мышление и поиск ошибок",
    "everyday": "Бытовые ситуации, планирование и полезные советы",
    "creative": "Творческие задания, идеи, рассказы и необычные концепции",
    "safety": "Безопасное поведение в интернете и ответственная помощь",
}

SYSTEM_PROMPT = (
    "Ты создаёшь качественные обучающие примеры для русскоязычного помощника. "
    "Не показывай ход мыслей и не добавляй комментарии. Не выдумывай факты; "
    "если вопрос требует точности, формулируй осторожно и отмечай неопределённость. "
    "Ответ должен быть полезным, естественным, понятным и соответствовать вопросу."
)


def ollama_generate(base_url: str, model: str, prompt: str, timeout: int) -> str:
    payload = {
        "model": model, "system": SYSTEM_PROMPT, "prompt": prompt,
        "stream": False, "format": "json",
        "options": {"temperature": 0.7, "num_predict": 900},
    }
    request = urllib.request.Request(
        base_url.rstrip("/") + "/api/generate",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"Ollama API недоступен или не ответил вовремя: {exc}") from exc
    text = data.get("response", "")
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError("Ollama вернула пустой ответ")
    return text.strip()


def parse_json_object(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"^\\s*\`\`\`(?:json)?\\s*|\\s*\`\`\`\\s*$", "", text.strip(), flags=re.I)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("Модель не вернула JSON-объект")
        value = json.loads(cleaned[start:end + 1])
    if not isinstance(value, dict):
        raise ValueError("Ожидался JSON-объект")
    return value


def make_prompt(category: str, index: int) -> str:
    return (
        f"Создай ОДИН новый обучающий диалог в категории {category}. Тематика: {CATEGORIES[category]}. "
        f"Номер задания: {index}. Выбери конкретную тему самостоятельно, не повторяй шаблонный вопрос. "
        'Верни строго JSON вида {"question":"...","answer":"..."}. '
        "Вопрос должен быть естественным и конкретным; ответ — на русском, содержательным, "
        "без выдуманных источников, обычно 2–6 абзацев и не более 1600 символов. "
        "Не включай thinking process, черновик, метакомментарии или слова о генерации."
    )


def build_record(data: dict[str, Any], category: str, index: int) -> dict[str, Any]:
    question, answer = data.get("question"), data.get("answer")
    if not isinstance(question, str) or not isinstance(answer, str):
        raise ValueError("В JSON должны быть строковые поля question и answer")
    return {
        "id": f"sft_{category}_{index:06d}", "category": category,
        "messages": [
            {"role": "user", "content": question.strip()},
            {"role": "assistant", "content": answer.strip()},
        ],
    }


def record_key(record: dict[str, Any]) -> str:
    messages = record.get("messages", [])
    prompt = normalize(messages[0].get("content", "")) if messages else ""
    answer = normalize(messages[1].get("content", "")) if len(messages) > 1 else ""
    return hashlib.sha256((prompt + "\\n" + answer).encode("utf-8")).hexdigest()


def split_records(records: list[dict[str, Any]], validation_percent: int, seed: int):
    train, validation = [], []
    for record in records:
        prompt = normalize(record["messages"][0]["content"])
        digest = hashlib.sha256(f"{seed}:{prompt}".encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") % 100
        (validation if bucket < validation_percent else train).append(record)
    if len(records) >= 2 and not validation:
        validation.append(train.pop())
    if len(records) >= 2 and not train:
        train.append(validation.pop())
    return train, validation


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\\n")


def load_progress(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                print(f"Предупреждение: повреждённая строка progress.jsonl:{line_number}")
                continue
            if isinstance(item, dict):
                records.append(item)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Shlepa SFT Factory — локальная генерация через Ollama")
    parser.add_argument("--model", default="qwen3.5:4b")
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--target", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("runs/sft-factory-100"))
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--validation-percent", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.target < 2 or args.timeout < 1 or not 1 <= args.validation_percent <= 40:
        parser.error("target должен быть >=2, timeout >0, validation-percent от 1 до 40")
    args.output.mkdir(parents=True, exist_ok=True)
    progress_path = args.output / "progress.jsonl"
    if progress_path.exists() and not args.resume:
        parser.error(f"{progress_path} уже существует. Используй --resume или другой --output")
    records = load_progress(progress_path) if args.resume else []
    accepted = [r for r in records if validate_record(r)[0]]
    seen = {record_key(r) for r in accepted}
    rejected, generated = Counter(), Counter()
    categories = list(CATEGORIES)
    attempts, max_attempts = 0, max(args.target * 4, args.target + 20)
    print(f"Shlepa SFT Factory | model={args.model} | target={args.target}")
    print("Ollama:", args.base_url)
    print("Внимание: эвристики не доказывают фактическую достоверность ответов.")
    while len(accepted) < args.target and attempts < max_attempts:
        category = categories[(len(accepted) + attempts) % len(categories)]
        attempts += 1
        try:
            raw = ollama_generate(args.base_url, args.model, make_prompt(category, attempts), args.timeout)
            record = build_record(parse_json_object(raw), category, attempts)
        except Exception as exc:
            rejected["generation_or_parse_error"] += 1
            print(f"[{attempts}] Ошибка генерации: {exc}")
            time.sleep(1)
            continue
        valid, reason = validate_record(record)
        if not valid:
            rejected[reason] += 1
            print(f"[{attempts}] Отклонено: {reason}")
            continue
        key = record_key(record)
        if key in seen:
            rejected["duplicate"] += 1
            print(f"[{attempts}] Дубликат — пропущен")
            continue
        seen.add(key)
        accepted.append(record)
        generated[category] += 1
        with progress_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\\n")
        print(f"[{len(accepted)}/{args.target}] Принят пример: {category}")
    train, validation = split_records(accepted, args.validation_percent, args.seed)
    write_jsonl(args.output / "train.jsonl", train)
    write_jsonl(args.output / "validation.jsonl", validation)
    report = {
        "model": args.model, "target": args.target, "accepted": len(accepted),
        "attempts": attempts, "train": len(train), "validation": len(validation),
        "generated_by_category": dict(generated), "rejected": dict(rejected),
        "note": "Структурные проверки и дедупликация не подтверждают фактическую достоверность. Проверьте выборку вручную.",
        "complete": len(accepted) >= args.target,
    }
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if len(accepted) < args.target:
        print("Цель не достигнута. Исправь причины отказов и продолжи с --resume.")


if __name__ == "__main__":
    main()
