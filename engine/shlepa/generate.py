"""Interactive text generation for a trained Shlepa checkpoint."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .model import ShlepaModel
from .tokenizer import ShlepaTokenizer


def generate_answer(model, tokenizer, prompt: str, device: torch.device,
                    max_new_tokens: int, temperature: float, top_k: int,
                    seed: int) -> str:
    ids = [
        tokenizer.bos_token_id,
        tokenizer._get_id("<user>"),
        *tokenizer.encode(prompt.strip()),
        tokenizer.special_token_ids["<end_turn>"],
        tokenizer._get_id("<assistant>"),
    ]
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    # Keep inference in FP32 initially for maximum compatibility.
    generated = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k if top_k > 0 else None,
        eos_token_id=tokenizer.special_token_ids["<end_turn>"],
    )
    new_ids = generated[0, len(ids):].tolist()
    return tokenizer.decode(new_ids).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with your trained Shlepa model.")
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/shlepa-sft-v2/best.pt"))
    parser.add_argument("--tokenizer", type=Path, default=Path("data/local/tokenizer-pretrain.json"))
    parser.add_argument("--prompt", type=str, help="Ask one question and exit; omit for interactive chat.")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40, help="Use 0 to disable top-k filtering.")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.temperature <= 0:
        parser.error("--temperature must be greater than zero")
    if args.top_k < 0:
        parser.error("--top-k cannot be negative")
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    if not args.tokenizer.is_file():
        parser.error(f"Tokenizer not found: {args.tokenizer}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Loading checkpoint: {args.checkpoint}")
    tokenizer = ShlepaTokenizer.from_file(args.tokenizer)
    model = ShlepaModel.from_checkpoint(str(args.checkpoint), map_location=str(device))
    if model.config.vocab_size != tokenizer.vocab_size:
        parser.error(
            f"Tokenizer mismatch: model vocab={model.config.vocab_size}, "
            f"tokenizer vocab={tokenizer.vocab_size}"
        )
    model.to(device)
    model.eval()
    print(f"Shlepa ready | {model.count_parameters():,} parameters | vocab {tokenizer.vocab_size}")
    print("Для выхода напиши /exit.\n")

    def respond(text: str, index: int) -> None:
        answer = generate_answer(
            model, tokenizer, text, device,
            args.max_new_tokens, args.temperature, args.top_k, args.seed + index,
        )
        print(f"Шлёпа: {answer or '<пустой ответ>'}\n")

    if args.prompt is not None:
        respond(args.prompt, 0)
        return

    index = 0
    while True:
        try:
            prompt = input("Ты: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nВыход из чата.")
            break
        if not prompt:
            continue
        if prompt.lower() in {"/exit", "exit", "quit"}:
            print("Пока!")
            break
        index += 1
        respond(prompt, index)




if __name__ == "__main__":
    main()
