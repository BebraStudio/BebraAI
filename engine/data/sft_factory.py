"""Multi-provider SFT dataset factory for Shlepa.

API keys are read only from environment variables. Generated examples are
heuristically checked; an optional LLM reviewer is a second opinion, not proof
of factual correctness.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .quality import normalize, validate_record

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEEDS = Path(__file__).with_name("starter_seeds.json")
DEFAULT_OUTPUT = ROOT / "data" / "sft" / "factory"
PROMPT_TEMPLATES = (
    "{prompt}",
    "Объясни, пожалуйста: {prompt}",
    "Можешь ответить на вопрос: {prompt}",
    "Подскажи: {prompt}",
)


class ProviderError(RuntimeError):
    """A provider is unavailable or returned an unusable response."""


def _http_json(url: str, payload: dict, headers: dict[str, str] | None = None,
               timeout: int = 60) -> dict:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
        raise ProviderError(str(error)) from error
    if not isinstance(data, dict):
        raise ProviderError("Provider returned a non-object response")
    return data


class Provider:
    name = "base"

    def generate(self, prompt: str, system: str) -> str:
        raise NotImplementedError


class OpenAICompatibleProvider(Provider):
    name = "openai"

    def __init__(self) -> None:
        self.api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        if not self.api_key:
            raise ProviderError("OPENAI_API_KEY is not set")

    def generate(self, prompt: str, system: str) -> str:
        data = _http_json(
            self.base_url + "/chat/completions",
            {"model": self.model, "temperature": 0.4,
             "messages": [{"role": "system", "content": system},
                          {"role": "user", "content": prompt}]},
            {"Authorization": "Bearer " + self.api_key},
        )
        try:
            return str(data["choices"][0]["message"]["content"]).strip()
        except (KeyError, IndexError, TypeError) as error:
            raise ProviderError("Unexpected OpenAI-compatible response shape") from error


class GeminiProvider(Provider):
    name = "gemini"

    def __init__(self) -> None:
        self.api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        if not self.api_key:
            raise ProviderError("GEMINI_API_KEY is not set")

    def generate(self, prompt: str, system: str) -> str:
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            + self.model + ":generateContent?key=" + self.api_key
        )
        data = _http_json(
            url,
            {"systemInstruction": {"parts": [{"text": system}]},
             "contents": [{"role": "user", "parts": [{"text": prompt}]}],
             "generationConfig": {"temperature": 0.4}},
        )
        try:
            parts = data["candidates"][0]["content"]["parts"]
            return "".join(str(part.get("text", "")) for part in parts).strip()
        except (KeyError, IndexError, TypeError) as error:
            raise ProviderError("Unexpected Gemini response shape") from error


class OllamaProvider(Provider):
    name = "ollama"

    def __init__(self) -> None:
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        self.model = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")
        self.timeout = int(os.getenv("OLLAMA_TIMEOUT", "240"))

    def generate(self, prompt: str, system: str) -> str:
        num_predict = int(os.getenv("OLLAMA_NUM_PREDICT", "320"))
        data = _http_json(
            self.base_url + "/api/chat",
            {"model": self.model, "stream": False, "think": False,
             "options": {"temperature": 0.4, "num_predict": num_predict},
             "messages": [{"role": "system", "content": system},
                          {"role": "user", "content": prompt}]},
            timeout=self.timeout,
        )
        try:
            return str(data["message"]["content"]).strip()
        except (KeyError, TypeError) as error:
            raise ProviderError("Unexpected Ollama response shape") from error


PROVIDER_TYPES = {
    "gemini": GeminiProvider,
    "openai": OpenAICompatibleProvider,
    "ollama": OllamaProvider,
}

ANSWER_SYSTEM = (
    "Ты создаёшь качественный обучающий пример для русскоязычного ИИ-ассистента Шлёпы. "
    "Ответь непосредственно на запрос пользователя по-русски, естественно, "
    "точно и понятно. Не выдумывай факты. Если данных недостаточно, честно "
    "обозначь неопределённость. Дай законченный ответ: не обрывай предложение, "
    "список или пример; перед завершением проверь, что последняя мысль закончена. "
    "Не заканчивай ответ запятой, двоеточием или незакрытой скобкой. "
    "Не добавляй заголовок или метки роли."
)
REVIEW_SYSTEM = (
    "Ты строгий редактор обучающих диалогов на русском языке. Оцени, отвечает "
    "ли ответ на вопрос, понятен ли он, не содержит ли явных фактических "
    "ошибок, бессмыслицы или опасных инструкций. Верни только JSON вида "
    '{"pass": true, "score": 5, "reason": "краткая причина"}. '
    "Не считай собственную оценку доказательством истинности."
)


def load_seeds(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Seed file must contain a JSON array")
    result, seen = [], set()
    for item in data:
        if not isinstance(item, dict):
            continue
        prompt = str(item.get("prompt", "")).strip()
        response = str(item.get("response", "")).strip()
        seed_id = str(item.get("id", "")).strip()
        category = str(item.get("category", "general")).strip()
        if not prompt or not response or not seed_id:
            continue
        key = normalize(prompt)
        if key and key not in seen:
            seen.add(key)
            result.append({"id": seed_id, "category": category,
                           "prompt": prompt, "reference": response})
    return result


def make_tasks(seeds: list[dict], limit: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    tasks = []
    for item in seeds:
        templates = PROMPT_TEMPLATES if item["category"] in {
            "everyday_knowledge", "science", "math", "language"
        } else PROMPT_TEMPLATES[:1]
        for template in templates:
            prompt = template.format(prompt=item["prompt"])
            digest = hashlib.sha256((item["id"] + "\0" + prompt).encode("utf-8")).hexdigest()[:12]
            tasks.append({
                "id": "factory:" + digest, "source_id": item["id"],
                "category": item["category"], "prompt": prompt,
                "reference": item["reference"],
            })
    rng.shuffle(tasks)
    return tasks[:limit]


def parse_review(text: str) -> tuple[bool, int, str]:
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return False, 0, "reviewer_invalid_json"
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return False, 0, "reviewer_invalid_json"
    score = int(data.get("score", 0))
    passed = data.get("pass") is True and score >= 4
    return passed, score, str(data.get("reason", ""))[:300]


def record_for(task: dict, answer: str, provider_name: str) -> dict:
    return {
        "id": task["id"], "source_id": task["source_id"],
        "category": task["category"], "source": "sft_factory",
        "provider": provider_name,
        "messages": [
            {"role": "user", "content": task["prompt"]},
            {"role": "assistant", "content": answer.strip()},
        ],
    }


def split_by_source(records: list[dict], ratio: float, seed: int):
    groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        groups[record["source_id"]].append(record)
    source_ids = sorted(groups)
    random.Random(seed).shuffle(source_ids)
    if ratio <= 0 or len(source_ids) < 2:
        return list(records), []
    count = min(max(1, round(len(source_ids) * ratio)), len(source_ids) - 1)
    validation_ids = set(source_ids[:count])
    return (
        [r for r in records if r["source_id"] not in validation_ids],
        [r for r in records if r["source_id"] in validation_ids],
    )


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_dataset(args: argparse.Namespace) -> dict:
    seeds = load_seeds(args.seeds)
    tasks = make_tasks(seeds, args.target, args.seed)
    if not tasks:
        raise ValueError("No tasks were produced from the seed file")

    providers, unavailable = [], {}
    for name in args.providers.split(","):
        name = name.strip().lower()
        if not name:
            continue
        if name not in PROVIDER_TYPES:
            unavailable[name] = "unknown_provider"
            continue
        try:
            providers.append(PROVIDER_TYPES[name]())
        except ProviderError as error:
            unavailable[name] = str(error)
    if not providers:
        raise ProviderError("No configured providers are available: " + json.dumps(unavailable))

    reviewer = None
    if args.reviewer:
        reviewer_name = args.reviewer.lower()
        if reviewer_name not in PROVIDER_TYPES:
            raise ProviderError("Unknown reviewer: " + reviewer_name)
        reviewer = PROVIDER_TYPES[reviewer_name]()

    args.output.mkdir(parents=True, exist_ok=True)
    progress_path = args.output / "progress.jsonl"
    rejected_path = args.output / "rejected.jsonl"
    accepted, rejected = [], Counter()
    provider_stats, seen, completed = Counter(), set(), set()
    if args.resume and rejected_path.exists():
        with rejected_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                reason = item.get("reason") if isinstance(item, dict) else None
                if reason:
                    rejected[str(reason)] += 1
    if args.resume and progress_path.exists():
        with progress_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(record, dict) and isinstance(record.get("messages"), list):
                    accepted.append(record)
                    completed.add(record.get("id"))
                    seen.add(tuple((m.get("role"), normalize(m.get("content", "")))
                                   for m in record["messages"] if isinstance(m, dict)))
                    provider_stats[str(record.get("provider", "unknown")) + ":accepted"] += 1
        print(f"Resuming: loaded {len(accepted)} accepted examples")
    else:
        progress_path.write_text("", encoding="utf-8")
    if not args.resume or not rejected_path.exists():
        rejected_path.write_text("", encoding="utf-8")
    for index, task in enumerate(tasks):
        if task["id"] in completed:
            continue
        start = index % len(providers)
        answer, provider = None, None
        errors = []
        for offset in range(len(providers)):
            candidate = providers[(start + offset) % len(providers)]
            try:
                answer = candidate.generate(task["prompt"], ANSWER_SYSTEM)
                provider = candidate
                break
            except ProviderError as error:
                provider_stats[candidate.name + ":errors"] += 1
                errors.append(candidate.name + ": " + str(error))
        if provider is None:
            reason = "provider_error"
            rejected[reason] += 1
            append_jsonl(rejected_path, {
                "id": task["id"], "source_id": task["source_id"],
                "category": task["category"], "provider": None,
                "prompt": task["prompt"], "answer": None,
                "reason": reason, "provider_errors": errors,
            })
            print(f"[{index + 1}/{len(tasks)}] REJECTED {task['id']}: provider_error", flush=True)
            continue

        record = record_for(task, answer, provider.name)
        valid, reason = validate_record(record)
        if not valid:
            rejected[reason] += 1
            provider_stats[provider.name + ":rejected"] += 1
            append_jsonl(rejected_path, {
                "id": task["id"], "source_id": task["source_id"],
                "category": task["category"], "provider": provider.name,
                "prompt": task["prompt"], "answer": answer,
                "reason": reason,
            })
            print(f"[{index + 1}/{len(tasks)}] REJECTED {task['id']}: {reason}", flush=True)
            continue
        key = tuple((m["role"], normalize(m["content"])) for m in record["messages"])
        if key in seen:
            reason = "duplicate"
            rejected[reason] += 1
            append_jsonl(rejected_path, {
                "id": task["id"], "source_id": task["source_id"],
                "category": task["category"], "provider": provider.name,
                "prompt": task["prompt"], "answer": answer,
                "reason": reason,
            })
            print(f"[{index + 1}/{len(tasks)}] REJECTED {task['id']}: {reason}", flush=True)
            continue

        if reviewer:
            try:
                review_text = reviewer.generate(
                    json.dumps({"question": task["prompt"], "answer": answer},
                               ensure_ascii=False),
                    REVIEW_SYSTEM,
                )
                passed, score, reason = parse_review(review_text)
            except ProviderError:
                passed, score, reason = False, 0, "reviewer_error"
            if not passed:
                rejection_reason = "review_rejected:" + (reason or str(score))
                rejected[rejection_reason] += 1
                append_jsonl(rejected_path, {
                    "id": task["id"], "source_id": task["source_id"],
                    "category": task["category"], "provider": provider.name,
                    "prompt": task["prompt"], "answer": answer,
                    "reason": rejection_reason,
                    "review": {"provider": reviewer.name, "score": score, "reason": reason},
                })
                print(f"[{index + 1}/{len(tasks)}] REJECTED {task['id']}: {rejection_reason}", flush=True)
                continue
            record["review"] = {"provider": reviewer.name, "score": score, "reason": reason}

        seen.add(key)
        accepted.append(record)
        completed.add(task["id"])
        with progress_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        provider_stats[provider.name + ":accepted"] += 1
        print(f"[{index + 1}/{len(tasks)}] ACCEPTED {task['id']} via {provider.name}", flush=True)
        if args.delay > 0:
            time.sleep(args.delay)

    if len(accepted) < 2:
        raise ProviderError(
            f"Only {len(accepted)} examples passed. Need at least 2; inspect report/rejections."
        )
    train, validation = split_by_source(accepted, args.validation_ratio, args.seed)
    write_jsonl(args.output / "train.jsonl", train)
    write_jsonl(args.output / "validation.jsonl", validation)
    report = {
        "requested_maximum": args.target, "tasks_attempted": len(tasks),
        "accepted": len(accepted), "train": len(train), "validation": len(validation),
        "providers": dict(sorted(provider_stats.items())),
        "unavailable_providers": unavailable,
        "reviewer": args.reviewer or None,
        "categories": dict(sorted(Counter(r["category"] for r in accepted).items())),
        "rejected": dict(sorted(rejected.items())),
        "limitations": [
            "The seed file determines topic coverage; paraphrases do not create new knowledge.",
            "Provider generation and LLM review can both be wrong; review does not prove factual correctness.",
            "Train/validation are split by source seed so prompt variants from one seed cannot leak across splits.",
            "Only structurally and linguistically screened examples are accepted; human review is recommended before training.",
        ],
    }
    (args.output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Accepted: {len(accepted)} | Train: {len(train)} | Validation: {len(validation)}")
    print(f"Output: {args.output.resolve()}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Shlepa SFT data with multiple providers")
    parser.add_argument("--seeds", type=Path, default=DEFAULT_SEEDS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--providers", default="gemini,openai,ollama",
                        help="Comma-separated generation providers; available providers are load-balanced")
    parser.add_argument("--reviewer", choices=sorted(PROVIDER_TYPES),
                        help="Optional independent provider that reviews each answer")
    parser.add_argument("--target", type=int, default=100)
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--delay", type=float, default=0.0)
    parser.add_argument("--resume", action="store_true",
                        help="Continue from accepted examples in output/progress.jsonl")
    args = parser.parse_args()
    if args.target < 2 or not 0 <= args.validation_ratio < 0.5 or args.delay < 0:
        parser.error("target must be >= 2, validation-ratio in [0, 0.5), delay >= 0")
    build_dataset(args)


if __name__ == "__main__":
    main()
