"""Unified data collection entry point for Shlepa pretraining and SFT.

Pretraining text and supervised conversations are written to separate datasets.
No MediaWiki API is used by this workflow.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from engine.data import collect_open_corpus, import_grandmaster


def collect_pretraining(args: argparse.Namespace) -> dict[str, Any]:
    output = Path(args.pretrain_output)
    stats = collect_open_corpus.collect(
        output=output,
        max_docs=args.max_docs,
        min_chars=args.min_chars,
        timeout=args.timeout,
        retries=args.retries,
        include_rusltc=not args.skip_rusltc,
        include_taiga=not args.skip_taiga,
    )
    print(f"Pretraining corpus saved to: {output.resolve()}")
    return stats


def collect_sft(args: argparse.Namespace) -> dict[str, Any]:
    sft_args = SimpleNamespace(
        target=args.sft_target,
        output=args.sft_output,
        tokenizer=args.tokenizer,
        max_seq_len=args.max_seq_len,
        validation_ratio=args.validation_ratio,
        seed=args.seed,
        max_scan=args.max_scan,
        min_quality_score=args.min_quality_score,
        streaming=args.streaming,
    )
    return import_grandmaster.import_dataset(sft_args)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect and prepare both Shlepa pretraining text and SFT conversations"
    )
    parser.add_argument(
        "stage", choices=("pretrain", "sft", "all"),
        help="Which training dataset to collect",
    )
    parser.add_argument("--pretrain-output", type=Path,
                        default=Path("data/pretrain/open_collected"))
    parser.add_argument("--sft-output", type=Path,
                        default=Path("runs/grandmaster-sft"))
    parser.add_argument("--tokenizer", type=Path,
                        default=Path("data/local/tokenizer-pretrain.json"))
    parser.add_argument("--max-docs", type=int, default=5000)
    parser.add_argument("--min-chars", type=int, default=300)
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--skip-rusltc", action="store_true")
    parser.add_argument("--skip-taiga", action="store_true")
    parser.add_argument("--sft-target", type=int, default=10000)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-scan", type=int, default=0)
    parser.add_argument("--min-quality-score", type=int, default=45)
    parser.add_argument("--streaming", action="store_true")
    args = parser.parse_args()

    if args.stage in {"pretrain", "all"}:
        if args.max_docs < 1 or args.min_chars < 1 or args.timeout < 1 or args.retries < 1:
            parser.error("pretraining collection limits must be positive")
        if args.skip_rusltc and args.skip_taiga:
            parser.error("at least one pretraining source must remain enabled")
    if args.stage in {"sft", "all"}:
        if args.sft_target < 2:
            parser.error("--sft-target must be at least 2")
        if args.max_seq_len < 2:
            parser.error("--max-seq-len must be at least 2")
        if not 0 <= args.validation_ratio < 0.5:
            parser.error("--validation-ratio must be in [0, 0.5)")
        if args.max_scan < 0:
            parser.error("--max-scan cannot be negative")
        if not 0 <= args.min_quality_score <= 100:
            parser.error("--min-quality-score must be between 0 and 100")

    if args.stage in {"pretrain", "all"}:
        print("\n========== PRETRAINING CORPUS ==========")
        collect_pretraining(args)
    if args.stage in {"sft", "all"}:
        print("\n========== SFT CONVERSATIONS ==========")
        collect_sft(args)


if __name__ == "__main__":
    main()
