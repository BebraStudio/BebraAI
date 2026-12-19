import json
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

from ai_v2.model import ShlepaAI, ShlepaConfig


# ============================================================
# SHLEPA AI — SFT CHAT SERVER
# ============================================================

ROOT = Path(__file__).resolve().parent

TOKENIZER_PATH = ROOT / "tokenizer.json"
CHECKPOINT_PATH = ROOT / "checkpoints" / "shlepa_sft_v1_best.pt"

MAX_NEW_TOKENS = 100
MAX_HISTORY_MESSAGES = 8

TEMPERATURE = 0.8
TOP_K = 40
TOP_P = 0.9


# ============================================================
# LOGGING
# ============================================================

def log(message):
    print(message, file=sys.stderr, flush=True)


# ============================================================
# LOAD MODEL
# ============================================================

def load_shlepa():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if not TOKENIZER_PATH.is_file():
        raise FileNotFoundError(
            f"Tokenizer not found: {TOKENIZER_PATH}"
        )

    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    log(f"Loading Shlepa on {device}...")

    tokenizer_config = Tokenizer.from_file(
        str(TOKENIZER_PATH)
    )

    tokenizer = (
        tokenizer_config.compile()
        if hasattr(tokenizer_config, "compile")
        else tokenizer_config
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True,
    )

    config = ShlepaConfig(**checkpoint["config"])

    model = ShlepaAI(config).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    # Special tokens

    bos_id = tokenizer.token_to_id("[BOS]")
    eos_id = tokenizer.token_to_id("[EOS]")
    user_id = tokenizer.token_to_id("[USER]")
    assistant_id = tokenizer.token_to_id("[ASSISTANT]")

    if bos_id is None:
        raise ValueError("Tokenizer has no [BOS] token")

    if eos_id is None:
        raise ValueError("Tokenizer has no [EOS] token")

    if user_id is None:
        raise ValueError("Tokenizer has no [USER] token")

    if assistant_id is None:
        raise ValueError("Tokenizer has no [ASSISTANT] token")

    log(
        f"Shlepa loaded. Parameters: "
        f"{sum(p.numel() for p in model.parameters()):,}"
    )

    return (
        model,
        tokenizer,
        device,
        config,
        bos_id,
        eos_id,
        user_id,
        assistant_id,
    )


# ============================================================
# BUILD PROMPT
# ============================================================

def build_prompt(
    messages,
    tokenizer,
    bos_id,
    eos_id,
    user_id,
    assistant_id,
):
    input_ids = [bos_id]

    for message in messages[-MAX_HISTORY_MESSAGES:]:

        if not isinstance(message, dict):
            continue

        role = message.get("role")
        content = message.get("content")

        if role not in ("user", "assistant"):
            continue

        if not isinstance(content, str):
            continue

        content = content.strip()

        if not content:
            continue

        marker = (
            user_id
            if role == "user"
            else assistant_id
        )

        input_ids.append(marker)

        input_ids.extend(
            tokenizer.encode(content).ids
        )

        # Exactly as in train_sft.py
        input_ids.append(eos_id)

    # Model must continue as assistant
    input_ids.append(assistant_id)

    return input_ids


# ============================================================
# SAMPLING
# ============================================================

def sample_next_token(logits):

    logits = logits / TEMPERATURE

    # Top-K

    if TOP_K > 0:

        k = min(TOP_K, logits.size(-1))

        values, _ = torch.topk(
            logits,
            k,
            dim=-1,
        )

        logits = logits.masked_fill(
            logits < values[:, -1].unsqueeze(-1),
            float("-inf"),
        )

    # Top-P

    if 0 < TOP_P < 1:

        sorted_logits, sorted_indices = torch.sort(
            logits,
            descending=True,
            dim=-1,
        )

        probabilities = torch.softmax(
            sorted_logits,
            dim=-1,
        )

        cumulative = torch.cumsum(
            probabilities,
            dim=-1,
        )

        remove = cumulative > TOP_P

        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False

        indices_to_remove = torch.zeros_like(
            logits,
            dtype=torch.bool,
        )

        indices_to_remove.scatter_(
            1,
            sorted_indices,
            remove,
        )

        logits = logits.masked_fill(
            indices_to_remove,
            float("-inf"),
        )

    probabilities = torch.softmax(
        logits,
        dim=-1,
    )

    return torch.multinomial(
        probabilities,
        num_samples=1,
    )


# ============================================================
# GENERATE REPLY
# ============================================================

@torch.inference_mode()
def generate_reply(
    messages,
    model,
    tokenizer,
    device,
    config,
    bos_id,
    eos_id,
    user_id,
    assistant_id,
):

    if not isinstance(messages, list) or not messages:
        raise ValueError("Empty conversation")

    prompt_ids = build_prompt(
        messages,
        tokenizer,
        bos_id,
        eos_id,
        user_id,
        assistant_id,
    )

    if not prompt_ids:
        raise ValueError("Empty prompt")

    tokens = torch.tensor(
        [prompt_ids[-config.block_size:]],
        dtype=torch.long,
        device=device,
    )

    generated = []

    for _ in range(MAX_NEW_TOKENS):

        context = tokens[:, -config.block_size:]

        logits, _ = model(context)

        next_token = sample_next_token(
            logits[:, -1, :]
        )

        token_id = next_token.item()

        # Stop on special dialogue tokens

        if token_id in (
            eos_id,
            user_id,
            assistant_id,
        ):
            break

        generated.append(token_id)

        tokens = torch.cat(
            [tokens, next_token],
            dim=1,
        )

    answer = tokenizer.decode(
        generated,
        skip_special_tokens=True,
    ).strip()

    if not answer:
        return "Пока не получилось сформировать ответ 😸"

    return answer


# ============================================================
# MAIN SERVER
# ============================================================

def main():

    try:

        (
            model,
            tokenizer,
            device,
            config,
            bos_id,
            eos_id,
            user_id,
            assistant_id,
        ) = load_shlepa()

    except Exception as error:

        log(f"Shlepa loading error: {error}")
        raise

    print(
        json.dumps(
            {
                "type": "ready",
                "device": str(device),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    # Read JSON requests from Electron

    for line in sys.stdin:

        line = line.strip()

        if not line:
            continue

        request_id = None

        try:

            request = json.loads(line)

            request_id = request.get("id")

            answer = generate_reply(
                request.get("messages"),
                model,
                tokenizer,
                device,
                config,
                bos_id,
                eos_id,
                user_id,
                assistant_id,
            )

            response = {
                "id": request_id,
                "answer": answer,
            }

        except Exception as error:

            log(f"Generation error: {error}")

            response = {
                "id": request_id,
                "error": str(error),
            }

        print(
            json.dumps(
                response,
                ensure_ascii=False,
            ),
            flush=True,
        )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()