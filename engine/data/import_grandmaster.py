"""Import and quality-filter Russian conversations for Shlepa SFT.

The importer uses a cached Arrow dataset by default, validates conversation
structure and tokenizer context, scores likely quality issues, deduplicates
prompts, and splits whole clusters (or prompt groups) between train/validation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from engine.data.quality import score_conversation

DATASET_NAME = "Vikhrmodels/GrandMaster-PRO-MAX"

ROLE_ALIASES = {
    "user": "user",
    "human": "user",
    "prompter": "user",
    "assistant": "assistant",
    "gpt": "assistant",
    "bot": "assistant",
}
INCOMPLETE_END_RE = re.compile(r"(?:[,;:]|—|–|\.\.\.|\.\.|[([{«„])\s*$")
CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")


def normalize_text(value: str) -> str:
    value = value.casefold().replace("ё", "е")
    return " ".join(re.findall(r"[а-яa-z0-9]+", value))


def stable_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def normalize_role(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    return ROLE_ALIASES.get(value.strip().casefold())


def extract_messages(conversation: Any) -> tuple[list[dict[str, str]] | None, str | None]:
    if not isinstance(conversation, list):
        return None, "invalid_conversation"

    messages: list[dict[str, str]] = []
    for item in conversation:
        if not isinstance(item, dict):
            return None, "invalid_message"
        raw_role = item.get("role", item.get("from"))
        raw_content = item.get("content", item.get("value"))
        if isinstance(raw_role, str) and raw_role.strip().casefold() == "system":
            # The current SFT format is deliberately limited to user/assistant
            # turns. System instructions are not imported from third parties.
            if messages:
                return None, "system_message_not_at_start"
            continue

        role = normalize_role(raw_role)
        if role is None:
            return None, "unknown_role"
        if not isinstance(raw_content, str):
            return None, "invalid_content"
        content = raw_content.strip()
        if not content:
            return None, "empty_message"
        if "\x00" in content:
            return None, "null_character"
        messages.append({"role": role, "content": content})

    if len(messages) < 2:
        return None, "conversation_too_short"
    if messages[0]["role"] != "user":
        return None, "conversation_must_start_with_user"
    if messages[-1]["role"] != "assistant":
        return None, "conversation_must_end_with_assistant"
    if len(messages) % 2:
        return None, "unpaired_turn"

    for index, message in enumerate(messages):
        expected = "user" if index % 2 == 0 else "assistant"
        if message["role"] != expected:
            return None, "invalid_role_order"

    return messages, None


def prompt_key(messages: list[dict[str, str]]) -> str:
    # All user turns are included, so multi-turn context is part of identity.
    prompt = "\n".join(
        normalize_text(message["content"])
        for message in messages
        if message["role"] == "user"
    )
    return stable_hash(prompt)


def conversation_id(messages: list[dict[str, str]]) -> str:
    payload = json.dumps(messages, ensure_ascii=False, sort_keys=True)
    return stable_hash(payload)


def count_tokens(messages: list[dict[str, str]], tokenizer: Any) -> int:
    # Matches engine.shlepa.train.encode_record:
    # BOS + (role token + content tokens + end_turn) for every message.
    total = 1
    for message in messages:
        total += 2 + len(tokenizer.encode(message["content"]))
    return total


def validate_messages(
    messages: list[dict[str, str]],
    tokenizer: Any,
    max_seq_len: int,
) -> str | None:
    user_text = " ".join(m["content"] for m in messages if m["role"] == "user")
    assistant_text = " ".join(
        m["content"] for m in messages if m["role"] == "assistant"
    )

    if len(user_text) < 5:
        return "user_too_short"
    if len(assistant_text) < 8:
        return "assistant_too_short"
    if len(user_text) > 12000 or len(assistant_text) > 24000:
        return "text_too_long"

    combined = user_text + " " + assistant_text
    if len(CYRILLIC_RE.findall(combined)) < 3:
        return "insufficient_cyrillic"
    if re.search(r"(.)\1{12,}", combined):
        return "repeated_character_run"

    for index in range(1, len(messages), 2):
        answer = messages[index]["content"].rstrip()
        if INCOMPLETE_END_RE.search(answer):
            return "incomplete_assistant_ending"
        if normalize_text(messages[index - 1]["content"]) == normalize_text(answer):
            return "identical_prompt_and_answer"

    if count_tokens(messages, tokenizer) > max_seq_len + 1:
        return "too_many_tokens"

    return None


def make_group_id(cluster: Any, key: str) -> str:
    try:
        cluster_number = int(cluster)
    except (TypeError, ValueError):
        cluster_number = -1
    if cluster_number >= 0:
        return f"cluster:{cluster_number}"
    return f"prompt:{key}"


def split_by_group(
    records: list[dict[str, Any]],
    validation_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    groups = sorted({str(record["group_id"]) for record in records})
    if validation_ratio <= 0 or len(groups) < 2:
        return list(records), []

    ranked = sorted(
        groups,
        key=lambda group: stable_hash(f"{seed}:{group}"),
    )
    validation_count = min(
        max(1, round(len(ranked) * validation_ratio)),
        len(ranked) - 1,
    )
    validation_groups = set(ranked[:validation_count])

    train = [r for r in records if r["group_id"] not in validation_groups]
    validation = [r for r in records if r["group_id"] in validation_groups]
    return train, validation


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def import_dataset(args: argparse.Namespace) -> dict[str, Any]:
    # Lazy import keeps unit tests and other data tools usable without the
    # optional Hugging Face dependency installed.
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError(
            "Missing dependency 'datasets'. Install it with: "
            "py -3.15 -m pip install -r engine/requirements.txt"
        ) from error

    from engine.shlepa.tokenizer import ShlepaTokenizer

    tokenizer = ShlepaTokenizer.from_file(args.tokenizer)
    dataset = load_dataset(DATASET_NAME, split="train", streaming=args.streaming)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    accepted: list[dict[str, Any]] = []
    rejected: Counter[str] = Counter()
    seen_prompts: set[str] = set()
    scanned = 0

    print(f"Dataset: {DATASET_NAME}")
    print(f"Target: {args.target:,} | Context: {args.max_seq_len} tokens")
    print("Mode: streaming iterator." if args.streaming else "Mode: cached Arrow dataset (avoids early-close socket errors).")

    for item in dataset:
        scanned += 1
        if args.max_scan and scanned > args.max_scan:
            break

        if item.get("prompt_lang") != "ru" or item.get("answer_lang") != "ru":
            rejected["not_russian_metadata"] += 1
            continue

        messages, reason = extract_messages(item.get("conversation"))
        if reason:
            rejected[reason] += 1
            continue

        reason = validate_messages(messages, tokenizer, args.max_seq_len)
        if reason:
            rejected[reason] += 1
            continue

        quality_score, quality_flags = score_conversation(messages)
        if quality_score < args.min_quality_score:
            rejected["quality_score_below_threshold"] += 1
            continue

        key = prompt_key(messages)
        if key in seen_prompts:
            rejected["duplicate_prompt"] += 1
            continue
        seen_prompts.add(key)

        cluster = item.get("cluster", -1)
        record = {
            "messages": messages,
            "source_id": conversation_id(messages),
            "group_id": make_group_id(cluster, key),
            "source": item.get("source", "unknown"),
            "cluster": cluster,
            "dataset": DATASET_NAME,
            "quality_score": quality_score,
            "quality_flags": quality_flags,
        }
        accepted.append(record)

        if len(accepted) % 500 == 0:
            print(
                f"Scanned {scanned:,} | accepted "
                f"{len(accepted):,}/{args.target:,}",
                flush=True,
            )
        if len(accepted) >= args.target:
            break

    train, validation = split_by_group(
        accepted, args.validation_ratio, args.seed
    )

    write_jsonl(output / "train.jsonl", train)
    write_jsonl(output / "validation.jsonl", validation)
    quality_review = [record for record in accepted if record["quality_flags"]]
    write_jsonl(output / "quality_review.jsonl", quality_review)
    quality_scores = [record["quality_score"] for record in accepted]
    quality_flag_counts = Counter(
        flag for record in accepted for flag in record["quality_flags"]
    )
    write_jsonl(
        output / "rejected_summary.jsonl",
        ({"reason": reason, "count": count}
         for reason, count in sorted(rejected.items())),
    )

    train_groups = {record["group_id"] for record in train}
    validation_groups = {record["group_id"] for record in validation}
    overlap = train_groups & validation_groups

    report = {
        "dataset": DATASET_NAME,
        "requested": args.target,
        "scanned": scanned,
        "accepted": len(accepted),
        "train": len(train),
        "validation": len(validation),
        "rejected": dict(sorted(rejected.items())),
        "quality": {
            "average_score": round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else None,
            "minimum_score": min(quality_scores) if quality_scores else None,
            "maximum_score": max(quality_scores) if quality_scores else None,
            "flagged_accepted": len(quality_review),
            "flag_counts": dict(sorted(quality_flag_counts.items())),
        },
        "max_seq_len": args.max_seq_len,
        "min_quality_score": args.min_quality_score,
        "quality_scoring": "heuristic_only_not_fact_checking",
        "streaming": args.streaming,
        "validation_ratio": args.validation_ratio,
        "seed": args.seed,
        "group_overlap": len(overlap),
        "target_reached": len(accepted) >= args.target,
        "limitations": [
            "Language metadata and heuristic filters do not prove factual correctness.",
            "Exact prompt deduplication does not remove every semantic duplicate.",
            "Imported answers may contain errors and should be manually sampled.",
            "The source dataset's answers were generated or curated externally.",
        ],
    }
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\nIMPORT COMPLETE")
    print(f"Scanned: {scanned:,}")
    print(f"Accepted: {len(accepted):,}")
    print(f"Train: {len(train):,} | Validation: {len(validation):,}")
    print(f"Group overlap: {len(overlap)}")
    print(f"Quality flagged for review: {len(quality_review)}")
    print(f"Average quality score: {report['quality']['average_score']}")
    print(f"Report: {(output / 'report.json').resolve()}")
    if len(accepted) < args.target:
        print("WARNING: target not reached; dataset ended or --max-scan was reached.")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import Russian GrandMaster-PRO-MAX conversations for Shlepa SFT"
    )
    parser.add_argument("--target", type=int, default=10000)
    parser.add_argument("--output", default="runs/grandmaster-10k")
    parser.add_argument(
        "--tokenizer", default="data/local/tokenizer-pretrain.json"
    )
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-scan", type=int, default=0)
    parser.add_argument("--min-quality-score", type=int, default=45,
                        help="Reject examples scoring below this heuristic threshold (0-100)")
    parser.add_argument("--streaming", action="store_true",
                        help="Use HF streaming; may trigger socket-close warnings on Windows")
    args = parser.parse_args()

    if args.target < 2:
        parser.error("--target must be at least 2")
    if args.max_seq_len < 2:
        parser.error("--max-seq-len must be at least 2")
    if not 0 <= args.validation_ratio < 0.5:
        parser.error("--validation-ratio must be in [0, 0.5)")
    if args.max_scan < 0:
        parser.error("--max-scan cannot be negative")
    if not 0 <= args.min_quality_score <= 100:
        parser.error("--min-quality-score must be between 0 and 100")

    import_dataset(args)


if __name__ == "__main__":
    main()
