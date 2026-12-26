"""Train Shlepa from random initialization on supervised conversation data."""
from __future__ import annotations

import argparse
import json
import random
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, Dataset

from .config import ShlepaConfig
from .model import ShlepaModel
from .tokenizer import ShlepaTokenizer

ROLE_TOKENS = {
    "system": "<system>",
    "user": "<user>",
    "assistant": "<assistant>",
}


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error
            if isinstance(item, dict) and isinstance(item.get("messages"), list):
                records.append(item)
    return records


def encode_record(record: dict, tokenizer: ShlepaTokenizer, max_length: int):
    ids = [tokenizer.bos_token_id]
    assistant_positions = [False]
    for message in record.get("messages", []):
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        content = str(message.get("content", "")).strip()
        if role not in ROLE_TOKENS or not content:
            continue
        role_id = tokenizer._get_id(ROLE_TOKENS[role])
        ids.append(role_id)
        assistant_positions.append(False)
        content_ids = tokenizer.encode(content)
        ids.extend(content_ids)
        assistant_positions.extend([role == "assistant"] * len(content_ids))
        ids.append(tokenizer.special_token_ids["<end_turn>"])
        assistant_positions.append(role == "assistant")

    ids = ids[: max_length + 1]
    assistant_positions = assistant_positions[: max_length + 1]
    if len(ids) < 2:
        return None
    inputs = ids[:-1]
    targets = [
        ids[index + 1] if assistant_positions[index + 1] else -100
        for index in range(len(ids) - 1)
    ]
    if all(value == -100 for value in targets):
        return None
    return {"input_ids": inputs, "targets": targets}


class ConversationDataset(Dataset):
    def __init__(self, records, tokenizer, max_length):
        self.examples = []
        skipped = 0
        for record in records:
            encoded = encode_record(record, tokenizer, max_length)
            if encoded is None:
                skipped += 1
            else:
                self.examples.append(encoded)
        if not self.examples:
            raise ValueError("No trainable assistant tokens found in dataset")
        self.skipped = skipped

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


def make_collate(pad_id: int):
    def collate(items):
        width = max(len(item["input_ids"]) for item in items)
        inputs, targets = [], []
        for item in items:
            padding = width - len(item["input_ids"])
            inputs.append(item["input_ids"] + [pad_id] * padding)
            targets.append(item["targets"] + [-100] * padding)
        return (
            torch.tensor(inputs, dtype=torch.long),
            torch.tensor(targets, dtype=torch.long),
        )
    return collate


def evaluate(model, loader, device, use_fp16):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for input_ids, targets in loader:
            input_ids = input_ids.to(device)
            targets = targets.to(device)
            context = (
                torch.autocast(device_type="cuda", dtype=torch.float16)
                if use_fp16 else nullcontext()
            )
            with context:
                _, loss = model(input_ids, targets)
            count = int((targets != -100).sum().item())
            if loss is not None and count:
                total_loss += float(loss.item()) * count
                total_tokens += count
    model.train()
    return total_loss / max(total_tokens, 1)


def main():
    parser = argparse.ArgumentParser(description="Train Shlepa from scratch")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=Path, help="Optional causal-pretraining checkpoint to fine-tune")
    parser.add_argument("--train", type=Path, action="append", required=True, help="Training JSONL; repeat to combine datasets")
    parser.add_argument("--validation", type=Path, action="append", required=True, help="Validation JSONL; repeat to combine datasets")
    parser.add_argument("--output", type=Path, default=Path("runs/shlepa-first"))
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-fp16", action="store_true")
    args = parser.parse_args()

    if min(args.steps, args.batch_size, args.grad_accum, args.eval_every) < 1:
        parser.error("steps, batch-size, grad-accum and eval-every must be positive")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    tokenizer = ShlepaTokenizer.from_file(args.tokenizer)
    train_records = [record for path in args.train for record in load_jsonl(path)]
    validation_records = [record for path in args.validation for record in load_jsonl(path)]
    train_data = ConversationDataset(train_records, tokenizer, args.max_seq_len)
    validation_data = ConversationDataset(validation_records, tokenizer, args.max_seq_len)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = device.type == "cuda" and not args.no_fp16
    config = ShlepaConfig(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=args.max_seq_len,
    )
    model = ShlepaModel(config)
    if args.init_checkpoint:
        checkpoint = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        if checkpoint.get("config") != config.to_dict():
            raise ValueError(
                "Pretraining checkpoint config does not match this tokenizer/model setup. "
                "Use the same tokenizer and max sequence length for pretraining and SFT."
            )
        model.load_state_dict(checkpoint["model"])
        print(f"Initialized from pretrained checkpoint: {args.init_checkpoint}")
    else:
        print("Initialized from RANDOM weights")
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, betas=(0.9, 0.95),
        weight_decay=0.1,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    collate = make_collate(tokenizer.pad_token_id)
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate, drop_last=False,
    )
    validation_loader = DataLoader(
        validation_data, batch_size=args.batch_size, shuffle=False,
        collate_fn=collate,
    )

    args.output.mkdir(parents=True, exist_ok=True)
    print("Shlepa training from RANDOM initialization")
    print(f"Device: {device} | FP16: {use_fp16}")
    print(f"Parameters: {model.count_parameters():,} | Vocabulary: {tokenizer.vocab_size}")
    print(f"Train conversations: {len(train_data)} | Validation: {len(validation_data)}")
    print("Objective: predict assistant message tokens only")

    best_validation = float("inf")
    step = 0
    model.train()
    train_iterator = iter(train_loader)
    while step < args.steps:
        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            try:
                input_ids, targets = next(train_iterator)
            except StopIteration:
                train_iterator = iter(train_loader)
                input_ids, targets = next(train_iterator)
            input_ids = input_ids.to(device)
            targets = targets.to(device)
            context = (
                torch.autocast(device_type="cuda", dtype=torch.float16)
                if use_fp16 else nullcontext()
            )
            with context:
                _, loss = model(input_ids, targets)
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
            }
            torch.save(checkpoint, args.output / "latest.pt")
            if validation_loss < best_validation:
                best_validation = validation_loss
                torch.save(checkpoint, args.output / "best.pt")
            model.train()

    print(f"Training finished. Best validation loss: {best_validation:.4f}")
    print(f"Checkpoints: {args.output.resolve()}")


if __name__ == "__main__":
    main()
