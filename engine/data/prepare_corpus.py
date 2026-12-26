"""Prepare one combined plain-text tokenizer corpus from Shlepa JSONL datasets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_records(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {error}") from error
            if not isinstance(record, dict):
                continue
            messages = record.get("messages", [])
            if isinstance(messages, list):
                yield messages


def prepare_corpus(inputs: list[Path], output: Path) -> tuple[int, int]:
    output.mkdir(parents=True, exist_ok=True)
    for old_file in output.glob("*.txt"):
        old_file.unlink()

    seen = set()
    corpus_lines = []
    message_count = 0

    for source in inputs:
        if not source.is_file():
            print(f"Skip missing dataset: {source}")
            continue

        source_count = 0
        for messages in read_records(source):
            for message in messages:
                if not isinstance(message, dict):
                    continue
                content = str(message.get("content", "")).strip()
                if not content:
                    continue
                key = content.casefold()
                if key in seen:
                    continue
                seen.add(key)
                corpus_lines.append(content)
                source_count += 1
                message_count += 1

        print(f"{source}: {source_count} unique messages collected")

    if message_count == 0:
        raise SystemExit("No messages found. Build the SFT datasets first.")

    destination = output / "corpus.txt"
    destination.write_text("\n\n".join(corpus_lines) + "\n", encoding="utf-8")
    print(f"Combined tokenizer corpus -> {destination}")
    return 1, message_count


def main():
    parser = argparse.ArgumentParser(description="Prepare Shlepa tokenizer corpus")
    parser.add_argument(
        "--input", type=Path, action="append", dest="inputs",
        help="JSONL dataset file; may be supplied more than once",
    )
    parser.add_argument("--output", type=Path, default=Path("data/corpus"))
    args = parser.parse_args()
    inputs = args.inputs or [
        Path("data/sft/conversations/train.jsonl"),
        Path("data/sft/starter/train.jsonl"),
    ]
    files, messages = prepare_corpus(inputs, args.output)
    print(f"Corpus ready: {files} text file, {messages} unique messages")
    print(f"Output: {args.output.resolve()}")


if __name__ == "__main__":
    main()
