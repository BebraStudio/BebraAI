"""Read-only quality audit for Shlepa's plain-text pretraining corpus."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

DEFAULT_INPUT = Path("data/pretrain")
DEFAULT_REPORT = Path("data/pretrain/audit_report.json")


def normalize_for_hash(text: str) -> str:
    return re.sub(r"\\s+", " ", text).casefold().strip()


def cyrillic_ratio(text: str) -> float:
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return 0.0
    return sum("\\u0400" <= char <= "\\u04FF" for char in letters) / len(letters)


def longest_repeated_run(text: str) -> int:
    longest = current = 0
    previous = None
    for char in text:
        current = current + 1 if char == previous else 1
        previous = char
        longest = max(longest, current)
    return longest


def inspect_text(text: str, *, min_chars: int = 300, min_words: int = 30,
                 min_cyrillic_ratio: float = 0.25, max_symbol_ratio: float = 0.20,
                 max_repeat_run: int = 8) -> dict[str, Any]:
    stripped = text.strip()
    words = re.findall(r"\\b[\\wЁё]+\\b", stripped, flags=re.UNICODE)
    letters = sum(char.isalpha() for char in stripped)
    symbols = sum(not char.isalnum() and not char.isspace() for char in stripped)
    symbol_ratio = symbols / max(len(stripped), 1)
    control_chars = sum(
        unicodedata.category(char) == "Cc" and char not in "\\n\\r\\t"
        for char in stripped
    )
    cyr_ratio = cyrillic_ratio(stripped)
    repeat_run = longest_repeated_run(stripped)

    flags: list[str] = []
    if not stripped:
        flags.append("empty")
    if len(stripped) < min_chars:
        flags.append("too_short")
    if len(words) < min_words:
        flags.append("too_few_words")
    if letters and cyr_ratio < min_cyrillic_ratio:
        flags.append("low_cyrillic_ratio")
    if "\\ufffd" in stripped:
        flags.append("replacement_character")
    if control_chars:
        flags.append("control_characters")
    if symbol_ratio > max_symbol_ratio:
        flags.append("high_symbol_ratio")
    if repeat_run > max_repeat_run:
        flags.append("long_repeated_character_run")

    return {
        "characters": len(stripped), "words": len(words),
        "cyrillic_ratio": round(cyr_ratio, 4),
        "symbol_ratio": round(symbol_ratio, 4),
        "control_characters": control_chars,
        "longest_repeated_run": repeat_run, "flags": flags,
    }


def audit_corpus(input_path: Path = DEFAULT_INPUT, *, min_chars: int = 300,
                 min_words: int = 30, min_cyrillic_ratio: float = 0.25,
                 max_symbol_ratio: float = 0.20, max_repeat_run: int = 8
                 ) -> dict[str, Any]:
    if not input_path.exists():
        raise FileNotFoundError(f"Corpus path does not exist: {input_path}")
    if input_path.is_file() and input_path.suffix.lower() != ".txt":
        raise ValueError(f"Input file must have a .txt extension: {input_path}")
    files = sorted(input_path.rglob("*.txt")) if input_path.is_dir() else [input_path]
    results: list[dict[str, Any]] = []
    hashes: dict[str, str] = {}
    duplicate_count = unreadable_count = 0
    flag_counts: Counter[str] = Counter()

    for path in files:
        relative = str(path.relative_to(input_path)) if input_path.is_dir() else path.name
        try:
            content = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as exc:
            unreadable_count += 1
            results.append({"file": relative, "status": "unreadable",
                            "error": str(exc), "flags": ["unreadable"]})
            flag_counts["unreadable"] += 1
            continue

        metrics = inspect_text(content, min_chars=min_chars, min_words=min_words,
                               min_cyrillic_ratio=min_cyrillic_ratio,
                               max_symbol_ratio=max_symbol_ratio,
                               max_repeat_run=max_repeat_run)
        digest = hashlib.sha256(normalize_for_hash(content).encode("utf-8")).hexdigest()
        duplicate_of = hashes.get(digest)
        if duplicate_of:
            metrics["flags"].append("duplicate")
            metrics["duplicate_of"] = duplicate_of
            duplicate_count += 1
        else:
            hashes[digest] = relative

        for flag in metrics["flags"]:
            flag_counts[flag] += 1
        metrics["file"] = relative
        metrics["status"] = "review" if metrics["flags"] else "ok"
        results.append(metrics)

    reviewed = sum(item["status"] == "review" for item in results)
    return {
        "input": str(input_path), "files_scanned": len(files),
        "files_ok": len(results) - reviewed - unreadable_count,
        "files_needing_review": reviewed, "unreadable_files": unreadable_count,
        "duplicate_files": duplicate_count,
        "total_characters": sum(item.get("characters", 0) for item in results),
        "flag_counts": dict(sorted(flag_counts.items())), "files": results,
        "note": "Read-only report. No corpus files were changed or deleted. "
                "Flags are review hints, not automatic quality verdicts.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit a plain-text corpus without modifying its files")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--min-chars", type=int, default=300)
    parser.add_argument("--min-words", type=int, default=30)
    parser.add_argument("--min-cyrillic-ratio", type=float, default=0.25)
    parser.add_argument("--max-symbol-ratio", type=float, default=0.20)
    parser.add_argument("--max-repeat-run", type=int, default=8)
    args = parser.parse_args()
    if min(args.min_chars, args.min_words, args.max_repeat_run) < 1:
        parser.error("min-chars, min-words and max-repeat-run must be positive")
    if not 0 <= args.min_cyrillic_ratio <= 1:
        parser.error("--min-cyrillic-ratio must be between 0 and 1")
    if not 0 <= args.max_symbol_ratio <= 1:
        parser.error("--max-symbol-ratio must be between 0 and 1")

    report = audit_corpus(
        args.input, min_chars=args.min_chars, min_words=args.min_words,
        min_cyrillic_ratio=args.min_cyrillic_ratio,
        max_symbol_ratio=args.max_symbol_ratio, max_repeat_run=args.max_repeat_run)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\\n",
                           encoding="utf-8")
    print("\\nShlepa corpus audit finished (READ ONLY)")
    print(f"Files scanned: {report['files_scanned']}")
    print(f"Looks okay: {report['files_ok']}")
    print(f"Need review: {report['files_needing_review']}")
    print(f"Unreadable: {report['unreadable_files']}")
    print(f"Duplicates: {report['duplicate_files']}")
    print(f"Total characters: {report['total_characters']:,}")
    print(f"Flags: {report['flag_counts']}")
    print(f"JSON report: {args.report.resolve()}")
    flagged = [item for item in report["files"] if item["status"] != "ok"]
    for item in flagged[:20]:
        print(f"  [{item['status']}] {item['file']}: {', '.join(item['flags'])}")
    if len(flagged) > 20:
        print(f"  ... and {len(flagged) - 20} more; see the JSON report.")


if __name__ == "__main__":
    main()
