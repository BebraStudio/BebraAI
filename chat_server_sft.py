import json
import sys
import hashlib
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

# Sampling обычно меньше зацикливается, чем чистый greedy decoding.
USE_GREEDY_DECODING = False

TEMPERATURE = 0.8
TOP_K = 40
TOP_P = 0.9
REPETITION_PENALTY = 1.12
REPETITION_CONTEXT = 64


# ============================================================
# LOGGING
# ============================================================

def log(message):
    print(f"[ShlepaSFT] {message}", file=sys.stderr, flush=True)


# ============================================================
# TOKENIZER
# ============================================================

def tokenizer_fingerprint():
    return hashlib.sha256(TOKENIZER_PATH.read_bytes()).hexdigest()


def load_tokenizer():
    tokenizer_config = Tokenizer.from_file(
        str(TOKENIZER_PATH)
    )

    if hasattr(tokenizer_config, "compile"):
        tokenizer = tokenizer_config.compile()
    else:
        tokenizer = tokenizer_config

    return tokenizer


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
            f"SFT checkpoint not found: {CHECKPOINT_PATH}"
        )

    log(f"Loading Shlepa on {device}...")

    tokenizer = load_tokenizer()

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True,
    )

    if "config" not in checkpoint:
        raise ValueError("Checkpoint has no model config")

    if "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint has no model weights")

    config = ShlepaConfig(
        **checkpoint["config"]
    )

    if tokenizer.get_vocab_size() != config.vocab_size:
        raise ValueError(
            "Tokenizer vocabulary size does not match model: "
            f"{tokenizer.get_vocab_size()} != {config.vocab_size}"
        )

    checkpoint_tokenizer_hash = checkpoint.get("tokenizer_sha256")
    current_tokenizer_hash = tokenizer_fingerprint()
    if checkpoint_tokenizer_hash:
        if checkpoint_tokenizer_hash != current_tokenizer_hash:
            raise ValueError(
                "Tokenizer SHA-256 does not match checkpoint. "
                "The model and tokenizer may use different token IDs."
            )
    else:
        log(
            "WARNING: checkpoint has no tokenizer_sha256; "
            "full tokenizer compatibility cannot be verified."
        )

    model = ShlepaAI(config).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.eval()

    special_tokens = {
        "pad": tokenizer.token_to_id("[PAD]"),
        "bos": tokenizer.token_to_id("[BOS]"),
        "eos": tokenizer.token_to_id("[EOS]"),
        "user": tokenizer.token_to_id("[USER]"),
        "assistant": tokenizer.token_to_id("[ASSISTANT]"),
    }

    for name, token_id in special_tokens.items():
        if token_id is None:
            raise ValueError(
                f"Tokenizer has no special token: {name}"
            )

    expected_special_ids = {
        "pad": 0,
        "bos": 2,
        "eos": 3,
        "user": 4,
        "assistant": 5,
    }
    if special_tokens != expected_special_ids:
        raise ValueError(
            "Special token IDs differ from the expected model format: "
            f"{special_tokens} != {expected_special_ids}"
        )

    log(
        f"Model loaded. Parameters: "
        f"{model.count_parameters():,}"
    )

    log(f"Device: {device}")

    log(
        f"Checkpoint stage: "
        f"{checkpoint.get('stage', 'unknown')}"
    )

    return (
        model,
        tokenizer,
        device,
        config,
        special_tokens,
    )


# ============================================================
# BUILD PROMPT
# ============================================================

def build_prompt(
    messages,
    tokenizer,
    special_tokens,
):

    input_ids = [
        special_tokens["bos"]
    ]

    valid_messages = []

    for message in messages:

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

        valid_messages.append({
            "role": role,
            "content": content,
        })

    # Сохраняем последние сообщения.
    valid_messages = valid_messages[-MAX_HISTORY_MESSAGES:]

    # Не начинаем обрезанную историю с ответа ассистента.
    if valid_messages and valid_messages[0]["role"] == "assistant":
        valid_messages = valid_messages[1:]

    for message in valid_messages:

        role = message["role"]
        content = message["content"]

        if role == "user":
            marker = special_tokens["user"]
        else:
            marker = special_tokens["assistant"]

        input_ids.append(marker)

        input_ids.extend(
            tokenizer.encode(content).ids
        )

        input_ids.append(
            special_tokens["eos"]
        )

    # Последний токен — начало ответа Шлёпы.
    input_ids.append(
        special_tokens["assistant"]
    )

    return input_ids


# ============================================================
# SAMPLING
# ============================================================

def sample_next_token(logits, context_tokens, special_tokens):

    logits = logits.clone()

    if REPETITION_PENALTY > 1.0:
        recent_tokens = torch.unique(
            context_tokens[0, -REPETITION_CONTEXT:]
        )

        for special_id in special_tokens.values():
            recent_tokens = recent_tokens[
                recent_tokens != special_id
            ]

        if recent_tokens.numel() > 0:
            recent_logits = logits[0].index_select(
                0,
                recent_tokens,
            )

            adjusted_logits = torch.where(
                recent_logits < 0,
                recent_logits * REPETITION_PENALTY,
                recent_logits / REPETITION_PENALTY,
            )

            logits[0].index_copy_(
                0,
                recent_tokens,
                adjusted_logits,
            )

    if USE_GREEDY_DECODING:
        return torch.argmax(
            logits,
            dim=-1,
            keepdim=True,
        )

    logits = logits / TEMPERATURE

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
    special_tokens,
):

    if not isinstance(messages, list) or not messages:
        raise ValueError("Empty conversation")

    prompt_ids = build_prompt(
        messages,
        tokenizer,
        special_tokens,
    )

    if not prompt_ids:
        raise ValueError("Empty prompt")

    tokens = torch.tensor(
        [prompt_ids[-config.block_size:]],
        dtype=torch.long,
        device=device,
    )

    generated = []

    stop_tokens = {
        special_tokens["eos"],
        special_tokens["user"],
        special_tokens["assistant"],
        special_tokens["bos"],
        special_tokens["pad"],
    }

    for _ in range(MAX_NEW_TOKENS):

        context = tokens[:, -config.block_size:]

        logits, _ = model(context)

        next_token = sample_next_token(
            logits[:, -1, :],
            context,
            special_tokens,
        )

        token_id = next_token.item()

        if token_id in stop_tokens:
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
            special_tokens,
        ) = load_shlepa()

    except Exception as error:

        log(f"Loading error: {error}")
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
                special_tokens,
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