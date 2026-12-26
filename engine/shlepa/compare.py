"""Compare the two locally trained Shlepa checkpoints on identical prompts."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .model import ShlepaModel
from .tokenizer import ShlepaTokenizer


DEFAULT_PROMPTS = [
    "Привет!",
    "Кто тебя создал?",
    "Что такое Minecraft?",
    "Реши: 25 × 4.",
    "Расскажи смешную историю.",
]


def load_pair(name: str, checkpoint_path: Path, tokenizer_path: Path, device):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"{name}: checkpoint not found: {checkpoint_path}")
    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"{name}: tokenizer not found: {tokenizer_path}")

    tokenizer = ShlepaTokenizer.from_file(tokenizer_path)
    model = ShlepaModel.from_checkpoint(str(checkpoint_path), map_location=str(device))
    model.to(device)
    model.eval()

    if model.config.vocab_size != tokenizer.vocab_size:
        raise ValueError(
            f"{name}: model vocab_size={model.config.vocab_size}, "
            f"but tokenizer vocab_size={tokenizer.vocab_size}. "
            "Checkpoint and tokenizer do not match."
        )
    return model, tokenizer


@torch.inference_mode()
def answer(model, tokenizer, prompt: str, device, max_new_tokens: int,
           temperature: float, top_k: int | None, seed: int) -> str:
    ids = [
        tokenizer.bos_token_id,
        tokenizer._get_id("<user>"),
        *tokenizer.encode(prompt),
        tokenizer.special_token_ids["<end_turn>"],
        tokenizer._get_id("<assistant>"),
    ]
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)

    # Same seed for each model/prompt pair to make sampling repeatable.
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    generated = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        eos_token_id=tokenizer.special_token_ids["<end_turn>"],
    )
    new_ids = generated[0, len(ids):].tolist()
    return tokenizer.decode(new_ids).strip()


def main():
    parser = argparse.ArgumentParser(
        description="Run the same prompts through old and corrected Shlepa models."
    )
    parser.add_argument("--old-checkpoint", type=Path, default=Path("runs/shlepa-first/best.pt"))
    parser.add_argument("--old-tokenizer", type=Path, default=Path("data/local/tokenizer.json"))
    parser.add_argument("--new-checkpoint", type=Path, default=Path("runs/shlepa-corrected/best.pt"))
    parser.add_argument("--new-tokenizer", type=Path, default=Path("data/local/tokenizer-corrected.json"))
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.temperature <= 0:
        parser.error("--temperature must be greater than zero")
    if args.top_k < 1:
        parser.error("--top-k must be positive")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print("Loading both checkpoints with their matching tokenizers...")

    old_model, old_tokenizer = load_pair(
        "Shlepa v1", args.old_checkpoint, args.old_tokenizer, device
    )
    new_model, new_tokenizer = load_pair(
        "Shlepa v2", args.new_checkpoint, args.new_tokenizer, device
    )

    print(f"Shlepa v1: {old_model.count_parameters():,} parameters | vocab {old_tokenizer.vocab_size}")
    print(f"Shlepa v2: {new_model.count_parameters():,} parameters | vocab {new_tokenizer.vocab_size}")
    print("\nGeneration settings: "
          f"max_new_tokens={args.max_new_tokens}, temperature={args.temperature}, "
          f"top_k={args.top_k}, seed={args.seed}")

    for index, prompt in enumerate(DEFAULT_PROMPTS, 1):
        print("\n" + "=" * 72)
        print(f"TEST {index}: {prompt}")
        print("-" * 72)

        old_text = answer(
            old_model, old_tokenizer, prompt, device,
            args.max_new_tokens, args.temperature, args.top_k, args.seed + index,
        )
        print("\n[SHLEPA V1]")
        print(old_text or "<пустой ответ>")

        new_text = answer(
            new_model, new_tokenizer, prompt, device,
            args.max_new_tokens, args.temperature, args.top_k, args.seed + index,
        )
        print("\n[SHLEPA V2]")
        print(new_text or "<пустой ответ>")

    print("\nComparison finished. The script does not modify either checkpoint.")


if __name__ == "__main__":
    main()
