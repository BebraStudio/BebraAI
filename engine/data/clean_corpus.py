"""Build a conservative, non-destructive cleaned copy of the pretraining corpus."""
from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from engine.data.audit_corpus import inspect_text

DEFAULT_INPUT = Path("data/pretrain")
DEFAULT_REPORT = DEFAULT_INPUT / "audit_report.json"
DEFAULT_OUTPUT = DEFAULT_INPUT / "cleaned"
TAIGA_PUNCTUATION_FLAGS = {"long_repeated_character_run"}
REPEATED_PUNCTUATION = re.compile(r"([^\\w\\s])\\1{3,}", flags=re.UNICODE)


def clean_repeated_punctuation(text: str) -> str:
    """Reduce runs of 4+ identical punctuation/symbols to three characters."""
    return REPEATED_PUNCTUATION.sub(lambda match: match.group(1) * 3, text)


def build_clean_corpus(
    input_dir: Path = DEFAULT_INPUT,
    report_path: Path = DEFAULT_REPORT,
    output_dir: Path = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    input_dir = input_dir.resolve()
    output_dir = output_dir.resolve()
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Corpus directory does not exist: {input_dir}")
    if output_dir.exists():
        raise FileExistsError(
            f"Output already exists: {output_dir}. Move it aside before rebuilding."
        )
    if output_dir == input_dir or input_dir in output_dir.parents:
        # The default output is intentionally inside input_dir; only the exact
        # input directory itself is forbidden.
        if output_dir == input_dir:
            raise ValueError("Output directory cannot be the input directory.")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    entries = report.get("files")
    if not isinstance(entries, list):
        raise ValueError("Audit report must contain a 'files' list.")

    output_dir.mkdir(parents=True)
    copied = cleaned = skipped = 0
    skip_reasons: Counter[str] = Counter()
    included: list[str] = []
    excluded: list[dict[str, str]] = []

    for item in entries:
        relative_name = item.get("file")
        if not isinstance(relative_name, str) or not relative_name:
            skipped += 1
            skip_reasons["invalid_report_entry"] += 1
            continue

        relative_path = Path(relative_name)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            skipped += 1
            skip_reasons["unsafe_path"] += 1
            excluded.append({"file": relative_name, "reason": "unsafe_path"})
            continue

        source = (input_dir / relative_path).resolve()
        try:
            source.relative_to(input_dir)
        except ValueError:
            skipped += 1
            skip_reasons["outside_input_directory"] += 1
            excluded.append({"file": relative_name, "reason": "outside_input_directory"})
            continue
        if not source.is_file() or source.suffix.lower() != ".txt":
            skipped += 1
            skip_reasons["missing_or_not_text"] += 1
            excluded.append({"file": relative_name, "reason": "missing_or_not_text"})
            continue

        status = item.get("status")
        flags = set(item.get("flags") or [])
        should_clean_taiga = (
            status == "review"
            and flags == TAIGA_PUNCTUATION_FLAGS
            and relative_path.parts
            and relative_path.parts[0] == "open_collected"
            and source.name.startswith("taiga_")
        )

        destination = output_dir / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)

        if status == "ok":
            shutil.copy2(source, destination)
            copied += 1
            included.append(relative_name)
            continue

        if should_clean_taiga:
            try:
                original = source.read_text(encoding="utf-8-sig")
            except (OSError, UnicodeError):
                skipped += 1
                skip_reasons["unreadable"] += 1
                excluded.append({"file": relative_name, "reason": "unreadable"})
                continue
            cleaned_text = clean_repeated_punctuation(original)
            remaining = inspect_text(cleaned_text)["flags"]
            if not remaining:
                destination.write_text(cleaned_text, encoding="utf-8")
                copied += 1
                cleaned += 1
                included.append(relative_name)
                continue

            reason = "still_flagged_after_punctuation_cleanup:" + ",".join(remaining)
        else:
            reason = "manual_review_required:" + ",".join(sorted(flags))

        skipped += 1
        skip_reasons[reason.split(":")[0]] += 1
        excluded.append({"file": relative_name, "reason": reason})

    result = {
        "input": str(input_dir),
        "audit_report": str(report_path),
        "output": str(output_dir),
        "files_copied": copied,
        "files_cleaned": cleaned,
        "files_skipped": skipped,
        "skip_reasons": dict(sorted(skip_reasons.items())),
        "included_files": included,
        "excluded_files": excluded,
        "note": (
            "Original corpus files were not changed or deleted. Only audit-clean "
            "files and Taiga files whose repeated punctuation could be safely "
            "normalized were copied."
        ),
    }
    (output_dir / "cleaning_report.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a conservative cleaned copy without deleting originals."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    result = build_clean_corpus(args.input, args.report, args.output)
    print("\nShlepa corpus cleaning finished (ORIGINALS PRESERVED)")
    print(f"Copied: {result['files_copied']}")
    print(f"Cleaned: {result['files_cleaned']}")
    print(f"Skipped: {result['files_skipped']}")
    print(f"Skip reasons: {result['skip_reasons']}")
    print(f"Output: {Path(result['output'])}")
    print(f"Report: {Path(result['output']) / 'cleaning_report.json'}")


if __name__ == "__main__":
    main()
