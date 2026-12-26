"""Build a Russian starter SFT dataset from reviewed examples and dialogues."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from .quality import normalize, validate_record

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(__file__).with_name("starter_seeds.json").parent
DEFAULT_SEEDS = DATA_DIR / "starter_seeds.json"
DEFAULT_DIALOGUES = DATA_DIR / "starter_dialogues.json"
DEFAULT_OUTPUT = ROOT / "data" / "sft" / "starter"

PROMPT_TEMPLATES = [
    "{prompt}",
    "Объясни, пожалуйста: {prompt}",
    "Можешь ответить на вопрос: {prompt}",
    "Подскажи: {prompt}",
]


def load_json_array(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON array")
    return [item for item in data if isinstance(item, dict)]


def load_seeds(path: Path) -> list[dict]:
    cleaned = []
    seen = set()
    for item in load_json_array(path):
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
    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": seed["response"]},
    ]
    suffix = hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode("utf-8")).hexdigest()[:10]
    return {
        "id": f"starter:{seed['id']}:{suffix}",
        "source_id": seed["id"],
        "category": seed["category"],
        "source": "curated_starter_seed",
        "messages": messages,
    }


def load_dialogue_records(path: Path) -> tuple[list[dict], Counter]:
    records = []
    rejected = Counter()
    for item in load_json_array(path):
        source_id = str(item.get("id", "")).strip()
        category = str(item.get("category", "conversation")).strip()
        messages = item.get("messages")
        if not source_id or not isinstance(messages, list):
            rejected["malformed_dialogue"] += 1
            continue
        record = {
            "id": f"dialogue:{source_id}",
            "source_id": source_id,
            "category": category,
            "source": "curated_multiturn_dialogue",
            "messages": messages,
        }
        valid, reason = validate_record(record)
        if not valid:
            rejected[reason] += 1
            continue
        records.append(record)
    return records, rejected


def build_records(
    seeds: list[dict],
    target: int,
    rng: random.Random,
    dialogues: list[dict] | None = None,
) -> tuple[list[dict], Counter]:
    candidates = []
    for seed in seeds:
        templates = PROMPT_TEMPLATES if seed["category"] in {
            "everyday_knowledge", "science", "math", "language"
        } else ["{prompt}"]
        for template in templates:
            candidates.append(make_record(seed, template.format(prompt=seed["prompt"])))

    if dialogues:
        for item in dialogues:
            source_id = str(item.get("id", "")).strip()
            record = {
                "id": f"dialogue:{source_id}",
                "source_id": source_id,
                "category": str(item.get("category", "conversation")),
                "source": "curated_multiturn_dialogue",
                "messages": item.get("messages", []),
            }
            candidates.append(record)

    rng.shuffle(candidates)
    accepted = []
    rejected = Counter()
    seen = set()
    for record in candidates:
        valid, reason = validate_record(record)
        if not valid:
            rejected[reason] += 1
            continue
        key = tuple((message["role"], normalize(message["content"])) for message in record["messages"])
        if key in seen:
            rejected["duplicate"] += 1
            continue
        seen.add(key)
        accepted.append(record)
        if len(accepted) >= target:
            break
    return accepted, rejected


def split_by_seed(records: list[dict], validation_ratio: float, rng: random.Random) -> tuple[list[dict], list[dict]]:
    """Split by source record so related variants never leak between splits."""
    groups = defaultdict(list)
    for record in records:
        groups[record["source_id"]].append(record)
    source_ids = list(groups)
    rng.shuffle(source_ids)

    if validation_ratio == 0 or len(source_ids) < 2:
        return list(records), []

    validation_source_count = max(1, round(len(source_ids) * validation_ratio))
    validation_source_count = min(validation_source_count, len(source_ids) - 1)
    validation_ids = set(source_ids[:validation_source_count])
    train = [record for record in records if record["source_id"] not in validation_ids]
    validation = [record for record in records if record["source_id"] in validation_ids]
    return train, validation


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\\n") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Shlepa's Russian starter SFT dataset")
    parser.add_argument("--level", choices=["starter"], default="starter")
    parser.add_argument("--seeds", type=Path, default=DEFAULT_SEEDS)
    parser.add_argument("--dialogues", type=Path, default=DEFAULT_DIALOGUES)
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
    dialogues, rejected_dialogues = load_dialogue_records(args.dialogues)
    records, rejected = build_records(seeds, args.target, random.Random(args.seed), dialogues)
    rejected.update(rejected_dialogues)
    if len(records) < 2:
        raise SystemExit("Not enough valid unique records to create a dataset.")

    train, validation = split_by_seed(records, args.validation_ratio, random.Random(args.seed))
    args.output.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output / "train.jsonl", train)
    write_jsonl(args.output / "validation.jsonl", validation)

    categories = Counter(record["category"] for record in records)
    sources = Counter(record["source"] for record in records)
    report = {
        "level": args.level,
        "seed_file": str(args.seeds),
        "dialogue_file": str(args.dialogues),
        "seed_records": len(seeds),
        "curated_dialogues": len(dialogues),
        "generated_unique_records": len(records),
        "requested_maximum": args.target,
        "train_records": len(train),
        "validation_records": len(validation),
        "categories": dict(sorted(categories.items())),
        "sources": dict(sorted(sources.items())),
        "rejected": dict(sorted(rejected.items())),
        "limitations": [
            "The target is a maximum; the builder never pads the dataset with duplicates.",
            "Question paraphrases reuse reviewed answers and do not add factual knowledge.",
            "Multi-turn examples are hand-authored scenarios, not automatically verified facts.",
            "Train/validation are split by source record to prevent related variants leaking across splits.",
            "This starter set is for pipeline validation and early conversation behavior, not broad language pretraining.",
            "Review all examples before serious training; automated checks cannot prove factual correctness.",
        ],
    }
    report_path = args.output / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")

    print(f"Shlepa Dataset Factory — {args.level}")
    print(f"Single-turn seeds: {len(seeds)} | Multi-turn dialogues: {len(dialogues)}")
    print(f"Unique accepted records: {len(records)} (requested maximum: {args.target})")
    print(f"Train: {len(train)} | Validation: {len(validation)}")
    print(f"Output: {args.output.resolve()}")
    print(f"Report: {report_path.resolve()}")
    if len(records) < args.target:
        print("Note: curated sources do not contain enough unique examples to reach the requested maximum.")


if __name__ == "__main__":
    main()
