"""Build a small, auditable Russian starter SFT dataset from curated seed facts.

This first version deliberately uses deterministic templates rather than pretending
that synthetic text is verified knowledge. The --target option is a maximum, not a
promise to manufacture that many unique high-quality examples.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from .quality import normalize, validate_record

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEEDS = Path(__file__).with_name("starter_seeds.json")
DEFAULT_OUTPUT = ROOT / "data" / "sft" / "starter"

PROMPT_TEMPLATES = [
    "{prompt}",
    "Объясни, пожалуйста: {prompt}",
    "Можешь ответить на вопрос: {prompt}",
    "Подскажи: {prompt}",
]


def load_seeds(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list):
        raise ValueError("Seed file must contain a JSON array")
    cleaned = []
    seen = set()
    for item in data:
        if not isinstance(item, dict):
            continue
        prompt = str(item.get("prompt", "")).strip()
        response = str(item.get("response", "")).strip()
        seed_id = str(item.get("id", "")).strip()
        category = str(item.get("category", "starter")).strip()
        if not prompt or not response or not seed_id:
            continue
        key = (normalize(prompt), normalize(response))
        if key in seen:
            continue
        seen.add(key)
        cleaned.append({"id": seed_id, "category": category, "prompt": prompt, "response": response})
    return cleaned


def make_record(seed: dict, prompt: str) -> dict:
    return {
        "id": f"starter:{seed['id']}:{abs(hash(normalize(prompt))) & 0xffffffff:08x}",
        "category": seed["category"],
        "source": "curated_starter_seed",
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": seed["response"]},
        ],
    }


def build_records(seeds: list[dict], target: int, rng: random.Random) -> tuple[list[dict], Counter]:
    candidates = []
    for seed in seeds:
        for template in PROMPT_TEMPLATES:
            prompt = template.format(prompt=seed["prompt"])
            candidates.append(make_record(seed, prompt))
    rng.shuffle(candidates)

    accepted = []
    rejected = Counter()
    seen = set()
    for record in candidates:
        valid, reason = validate_record(record)
        if not valid:
            rejected[reason] += 1
            continue
        key = tuple(normalize(message["content"]) for message in record["messages"])
        if key in seen:
            rejected["duplicate"] += 1
            continue
        seen.add(key)
        accepted.append(record)
        if len(accepted) >= target:
            break
    return accepted, rejected


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Shlepa's Russian starter SFT dataset")
    parser.add_argument("--level", choices=["starter"], default="starter")
    parser.add_argument("--seeds", type=Path, default=DEFAULT_SEEDS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--target", type=int, default=1000, help="Maximum number of records; never pads with duplicates")
    parser.add_argument("--validation-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.target < 1:
        parser.error("--target must be at least 1")
    if not 0.0 <= args.validation_ratio < 0.5:
        parser.error("--validation-ratio must be between 0 and 0.5")

    seeds = load_seeds(args.seeds)
    if not seeds:
        raise SystemExit("No usable seeds found. Check the --seeds JSON file.")

    records, rejected = build_records(seeds, args.target, random.Random(args.seed))
    if len(records) < 2:
        raise SystemExit("Not enough valid unique records to create train/validation files.")

    split_rng = random.Random(args.seed)
    split_rng.shuffle(records)
    validation_count = max(1, round(len(records) * args.validation_ratio)) if args.validation_ratio else 0
    validation = records[:validation_count]
    train = records[validation_count:]

    args.output.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output / "train.jsonl", train)
    write_jsonl(args.output / "validation.jsonl", validation)

    categories = Counter(record["category"] for record in records)
    report = {
        "level": args.level,
        "seed_file": str(args.seeds),
        "seed_records": len(seeds),
        "generated_unique_records": len(records),
        "requested_maximum": args.target,
        "train_records": len(train),
        "validation_records": len(validation),
        "categories": dict(sorted(categories.items())),
        "rejected": dict(sorted(rejected.items())),
        "limitations": [
            "The target is a maximum; the builder never pads the dataset with duplicates.",
            "Prompt paraphrases reuse the curated answer and do not add new factual knowledge.",
            "This starter set is for pipeline smoke tests and early conversational behavior, not broad language pretraining.",
            "Review seed answers before serious training; automated checks cannot prove factual correctness.",
        ],
    }
    report_path = args.output / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Shlepa Dataset Factory — {args.level}")
    print(f"Seeds: {len(seeds)}")
    print(f"Unique accepted records: {len(records)} (requested maximum: {args.target})")
    print(f"Train: {len(train)} | Validation: {len(validation)}")
    print(f"Output: {args.output.resolve()}")
    print(f"Report: {report_path.resolve()}")
    if len(records) < args.target:
        print("Note: the seed bank did not contain enough unique examples to reach the requested maximum.")


if __name__ == "__main__":
    main()
