"""Causal language-model pretraining for Shlepa on plain-text documents."""
from __future__ import annotations

import argparse
import random
import re
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, Dataset

from .config import ShlepaConfig
from .model import ShlepaModel
from .tokenizer import ShlepaTokenizer


def find_documents(paths: list[Path]) -> list[str]:
    """Read UTF-8 text files and split them into blank-line-separated documents."""
    documents: list[str] = []
    for source in paths:
        if source.is_dir():
            files = sorted(source.rglob("*.txt"))
        elif source.is_file() and source.suffix.lower() == ".txt":
            files = [source]
        else:
            raise FileNotFoundError(f"Input must be a .txt file or directory: {source}")

        for path in files:
            text = path.read_text(encoding="utf-8-sig")
            documents.extend(
                part.strip() for part in re.split(r"\n\s*\n", text)
                if part.strip()
            )
    return documents


def encode_documents(
    documents: list[str], tokenizer: ShlepaTokenizer
) -> list[list[int]]:
    encoded = []
    for document in documents:
        token_ids = tokenizer.encode(document)
        if token_ids:
            token_ids.append(tokenizer.eos_token_id)
            encoded.append(token_ids)
    return encoded


def split_documents(
    documents: list[list[int]], validation_ratio: float, seed: int
) -> tuple[list[list[int]], list[list[int]]]:
    if len(documents) < 2:
        raise ValueError(
            "Pretraining needs at least two documents so validation can be held out. "
            "Separate documents with blank lines in your .txt files."
        )
    indices = list(range(len(documents)))
    random.Random(seed).shuffle(indices)
    validation_count = max(1, round(len(indices) * validation_ratio))
    validation_count = min(validation_count, len(indices) - 1)
    validation_ids = set(indices[:validation_count])
    train = [doc for i, doc in enumerate(documents) if i not in validation_ids]
    validation = [doc for i, doc in enumerate(documents) if i in validation_ids]
    return train, validation


def make_blocks(documents: list[list[int]], sequence_length: int) -> list[list[int]]:
    """Pack document tokens into non-overlapping next-token training blocks."""
    stream = [token for document in documents for token in document]
    block_width = sequence_length + 1
    usable = len(stream) // block_width * block_width
    return [
        stream[start:start + block_width]
        for start in range(0, usable, block_width)
    ]


class TokenBlockDataset(Dataset):
    def __init__(self, blocks: list[list[int]]) -> None:
        if not blocks:
            raise ValueError(
                "No complete training blocks were produced. Add more text or "
                "reduce --max-seq-len."
            )
        self.blocks = torch.tensor(blocks, dtype=torch.long)

    def __len__(self) -> int:
        return self.blocks.size(0)

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.blocks[index]


def evaluate(model, loader, device, use_fp16: bool) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for blocks in loader:
            blocks = blocks.to(device)
            inputs, targets = blocks[:, :-1], blocks[:, 1:]
            context = (
                torch.autocast(device_type="cuda", dtype=torch.float16)
                if use_fp16 else nullcontext()
            )
            with context:
                _, loss = model(inputs, targets)
            count = targets.numel()
            total_loss += float(loss.item()) * count
            total_tokens += count
    model.train()
    return total_loss / max(total_tokens, 1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pretrain Shlepa as a causal language model on plain text"
    )
    parser.add_argument("--input", type=Path, action="append", required=True,
                        help="UTF-8 .txt file or directory; repeat to add sources")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/shlepa-pretrain"))
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--validation-ratio", type=float, default=0.05)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-fp16", action="store_true")
    args = parser.parse_args()

    if min(args.steps, args.batch_size, args.grad_accum, args.max_seq_len,
           args.eval_every) < 1:
        parser.error("steps, batch-size, grad-accum, max-seq-len and eval-every must be positive")
    if not 0.0 < args.validation_ratio < 0.5:
        parser.error("--validation-ratio must be greater than 0 and less than 0.5")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    tokenizer = ShlepaTokenizer.from_file(args.tokenizer)
    documents = find_documents(args.input)
    encoded = encode_documents(documents, tokenizer)
    train_docs, validation_docs = split_documents(
        encoded, args.validation_ratio, args.seed
    )
    train_blocks = make_blocks(train_docs, args.max_seq_len)
    validation_blocks = make_blocks(validation_docs, args.max_seq_len)

    train_data = TokenBlockDataset(train_blocks)
    validation_data = TokenBlockDataset(validation_blocks)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = device.type == "cuda" and not args.no_fp16

    config = ShlepaConfig(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=args.max_seq_len,
    )
    model = ShlepaModel(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, betas=(0.9, 0.95),
        weight_decay=0.1,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True, drop_last=False
    )
    validation_loader = DataLoader(
        validation_data, batch_size=args.batch_size, shuffle=False
    )

    args.output.mkdir(parents=True, exist_ok=True)
    print("Shlepa causal pretraining from RANDOM initialization")
    print(f"Device: {device} | FP16: {use_fp16}")
    print(f"Parameters: {model.count_parameters():,} | Vocabulary: {tokenizer.vocab_size}")
    print(f"Documents: {len(encoded)} | Train blocks: {len(train_data)} | "
          f"Validation blocks: {len(validation_data)}")
    print("Objective: predict every next text token (causal language modeling)")
    print("Note: this is a small-model experiment; useful language ability requires "
          "a large, clean, legally usable corpus.")

    best_validation = float("inf")
    step = 0
    model.train()
    train_iterator = iter(train_loader)
    while step < args.steps:
        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            try:
                blocks = next(train_iterator)
            except StopIteration:
                train_iterator = iter(train_loader)
                blocks = next(train_iterator)
            blocks = blocks.to(device)
            inputs, targets = blocks[:, :-1], blocks[:, 1:]
            context = (
                torch.autocast(device_type="cuda", dtype=torch.float16)
                if use_fp16 else nullcontext()
            )
            with context:
                _, loss = model(inputs, targets)
                scaled_loss = loss / args.grad_accum
            scaler.scale(scaled_loss).backward()

        scaler.unscale_(optimizer)
        clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        step += 1

        if step % args.eval_every == 0 or step == args.steps:
            validation_loss = evaluate(
                model, validation_loader, device, use_fp16
            )
            print(f"step {step}/{args.steps} | validation loss {validation_loss:.4f}")
            checkpoint = {
                "config": config.to_dict(),
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": step,
                "validation_loss": validation_loss,
                "tokenizer": str(args.tokenizer),
                "seed": args.seed,
                "training_objective": "causal_language_modeling",
            }
            torch.save(checkpoint, args.output / "latest.pt")
            if validation_loss < best_validation:
                best_validation = validation_loss
                torch.save(checkpoint, args.output / "best.pt")
            model.train()

    print(f"Pretraining finished. Best validation loss: {best_validation:.4f}")
    print(f"Checkpoints: {args.output.resolve()}")


if __name__ == "__main__":
    main()
