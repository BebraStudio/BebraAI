"""Command-line entry point for training the Shlepa tokenizer."""
import argparse

from .tokenizer import ShlepaTokenizer, find_text_files


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Shlepa BPE tokenizer")
    parser.add_argument("--input", required=True, help="Folder containing .txt files")
    parser.add_argument("--output", required=True, help="Output tokenizer.json path")
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--min-frequency", type=int, default=2)
    args = parser.parse_args()
    files = find_text_files(args.input)
    if not files:
        raise SystemExit(f"No .txt files found in {args.input}")
    tokenizer = ShlepaTokenizer.train(
        files, vocab_size=args.vocab_size, min_frequency=args.min_frequency
    )
    tokenizer.save(args.output)
    print(f"Tokenizer saved: {args.output}")
    print(f"Training files: {len(files)}")
    print(f"Actual vocabulary size: {tokenizer.vocab_size}")
    print(f"Special token IDs: {tokenizer.special_token_ids}")


if __name__ == "__main__":
    main()
