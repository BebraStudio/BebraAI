"""Build a small, reviewed multi-turn Russian conversation SFT set."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from .quality import normalize, validate_record

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEEDS = Path(__file__).with_name("dialogue_seeds.json")
DEFAULT_OUTPUT = ROOT / "data" / "sft" / "conversations"


def load_dialogue_seeds(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Dialogue seed file must contain a JSON array")
    result, seen = [], set()
    for item in data:
        if not isinstance(item, dict):
            continue
        seed_id = str(item.get("id", "")).strip()
        category = str(item.get("category", "conversation")).strip()
        raw_messages = item.get("messages")
        if not seed_id or not isinstance(raw_messages, list):
            continue
        messages = []
        for pair in raw_messages:
            if not isinstance(pair, list) or len(pair) != 2:
                messages = []
                break
            role, content = pair
            messages.append({"role": role, "content": content})
        record = {"id": seed_id, "category": category, "messages": messages}
        valid, _ = validate_record(record)
        if not valid:
            continue
        key = tuple((m["role"], normalize(m["content"])) for m in messages)
        if key in seen:
            continue
        seen.add(key)
        result.append(record)
    return result


def build_dialogues(seeds: list[dict], target: int, rng: random.Random):
    candidates = []
    for seed in seeds:
        digest = hashlib.sha256(seed["id"].encode("utf-8")).hexdigest()[:10]
        candidates.append({
            "id": f"conversation:{seed['id']}:{digest}",
            "seed_id": seed["id"],
            "category": seed["category"],
            "source": "curated_dialogue_seed",
            "messages": seed["messages"],
        })
    rng.shuffle(candidates)
    accepted, rejected, seen = [], Counter(), set()
    for record in candidates:
        valid, reason = validate_record(record)
        if not valid:
            rejected[reason] += 1
            continue
        key = tuple((m["role"], normalize(m["content"])) for m in record["messages"])
        if key in seen:
            rejected["duplicate"] += 1
            continue
        seen.add(key)
        accepted.append(record)
        if len(accepted) >= target:
            break
    return accepted, rejected


def split_by_seed(records, ratio: float, rng: random.Random):
    shuffled = list(records)
    rng.shuffle(shuffled)
    if ratio == 0 or len(shuffled) < 2:
        return list(records), []
    count = min(max(1, round(len(shuffled) * ratio)), len(shuffled) - 1)
    validation_ids = {item["seed_id"] for item in shuffled[:count]}
    return ([r for r in records if r["seed_id"] not in validation_ids],
            [r for r in records if r["seed_id"] in validation_ids])


def write_jsonl(path: Path, records: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Build Shlepa multi-turn Russian conversation dataset")
    parser.add_argument("--seeds", type=Path, default=DEFAULT_SEEDS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--target", type=int, default=1000, help="Maximum number of reviewed dialogue seeds")
    parser.add_argument("--validation-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.target < 1:
        parser.error("--target must be at least 1")
    if not 0 <= args.validation_ratio < 0.5:
        parser.error("--validation-ratio must be between 0 and 0.5")
    seeds = load_dialogue_seeds(args.seeds)
    records, rejected = build_dialogues(seeds, args.target, random.Random(args.seed))
    if len(records) < 2:
        raise SystemExit("Need at least two valid unique dialogue seeds.")
    train, validation = split_by_seed(records, args.validation_ratio, random.Random(args.seed))
    args.output.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output / "train.jsonl", train)
    write_jsonl(args.output / "validation.jsonl", validation)
    report = {
        "level": "conversations",
        "seed_records": len(seeds),
        "generated_unique_dialogues": len(records),
        "requested_maximum": args.target,
        "train_dialogues": len(train),
        "validation_dialogues": len(validation),
        "categories": dict(sorted(Counter(r["category"] for r in records).items())),
        "turn_counts": dict(sorted(Counter(str(len(r["messages"])) for r in records).items())),
        "rejected": dict(sorted(rejected.items())),
        "limitations": [
            "The builder copies reviewed dialogues; it does not invent new facts or expand the dataset with paraphrases.",
            "The target is a maximum, not a promise.",
            "Review factual answers and licensing before serious training.",
            "This small set teaches dialogue format and context-following, not broad Russian language ability."
        ]
    }
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Shlepa conversation dataset: {len(records)} dialogues")
    print(f"Train: {len(train)} | Validation: {len(validation)}")
    print(f"Output: {args.output.resolve()}")


if __name__ == "__main__":
    main()
