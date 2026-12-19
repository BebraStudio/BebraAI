
import torch
from pathlib import Path
from tokenizers import Tokenizer

from ai_v2.model import ShlepaAI, ShlepaConfig


ROOT = Path(__file__).resolve().parent

TOKENIZER_PATH = ROOT / "tokenizer.json"
CHECKPOINT_PATH = ROOT / "checkpoints" / "shlepa_sft_v1_best.pt"

TEMPERATURE = 0.8
TOP_K = 40
TOP_P = 0.9

MAX_NEW_TOKENS = 100
REPETITION_PENALTY = 1.10
MAX_HISTORY_MESSAGES = 10


def load_shlepa():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Загрузка Шлёпы...")
    print(f"Устройство: {device}")

    if device.type == "cuda":
        print(f"Видеокарта: {torch.cuda.get_device_name(0)}")

    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(
            f"Нет токенизатора: {TOKENIZER_PATH}"
        )

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Нет SFT checkpoint: {CHECKPOINT_PATH}"
        )

    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True
    )

    config = ShlepaConfig(**checkpoint["config"])

    model = ShlepaAI(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    special_tokens = {
        name: tokenizer.token_to_id(name)
        for name in [
            "[BOS]",
            "[USER]",
            "[ASSISTANT]",
            "[EOS]",
            "[PAD]"
        ]
    }

    for name in ["[BOS]", "[USER]", "[ASSISTANT]", "[EOS]"]:
        if special_tokens[name] is None:
            raise ValueError(
                f"В токенизаторе отсутствует {name}"
            )

    print("Мозг Шлёпы загружен!")
    print(f"Checkpoint: {CHECKPOINT_PATH.name}")
    print(
        f"Параметров: {sum(p.numel() for p in model.parameters()):,}"
    )
    print()

    return model, tokenizer, device, special_tokens


def sample_next_token(logits, generated):
    logits = logits.clone()

    # Защита от повторения уже сгенерированных токенов.
    if generated and REPETITION_PENALTY > 1.0:
        used_tokens = set(generated)

        for token_id in used_tokens:
            if logits[0, token_id] < 0:
                logits[0, token_id] *= REPETITION_PENALTY
            else:
                logits[0, token_id] /= REPETITION_PENALTY

    logits = logits / TEMPERATURE

    # Top-K
    if TOP_K > 0:
        k = min(TOP_K, logits.size(-1))
        values, _ = torch.topk(logits, k)

        threshold = values[:, -1].unsqueeze(-1)

        logits = logits.masked_fill(
            logits < threshold,
            float("-inf")
        )

    # Top-P
    if 0 < TOP_P < 1:
        sorted_logits, sorted_indices = torch.sort(
            logits,
            descending=True,
            dim=-1
        )

        probabilities = torch.softmax(
            sorted_logits,
            dim=-1
        )

        cumulative = torch.cumsum(
            probabilities,
            dim=-1
        )

        remove = cumulative > TOP_P
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False

        indices_to_remove = torch.zeros_like(
            logits,
            dtype=torch.bool
        )

        indices_to_remove.scatter_(
            1,
            sorted_indices,
            remove
        )

        logits = logits.masked_fill(
            indices_to_remove,
            float("-inf")
        )

    probabilities = torch.softmax(logits, dim=-1)

    return torch.multinomial(
        probabilities,
        num_samples=1
    )


def build_prompt(tokenizer, history, user_text, special):
    bos = special["[BOS]"]
    user = special["[USER]"]
    assistant = special["[ASSISTANT]"]
    eos = special["[EOS]"]

    token_ids = [bos]

    for user_message, assistant_message in history:
        token_ids.append(user)
        token_ids.extend(tokenizer.encode(user_message).ids)
        token_ids.append(eos)

        token_ids.append(assistant)
        token_ids.extend(tokenizer.encode(assistant_message).ids)
        token_ids.append(eos)

    # Последнее сообщение пользователя.
    token_ids.append(user)
    token_ids.extend(tokenizer.encode(user_text).ids)
    token_ids.append(eos)

    # Модель должна продолжить с маркера ассистента.
    # Его предсказание остаётся частью обученной задачи.
    block_size = getattr(tokenizer, "block_size", None)

    return token_ids


@torch.inference_mode()
def generate(model, tokenizer, device, special, history, prompt):
    token_ids = build_prompt(
        tokenizer,
        history,
        prompt,
        special
    )

    block_size = model.config.block_size

    # Оставляем только последние токены,
    # если история превышает контекст модели.
    token_ids = token_ids[-block_size:]

    tokens = torch.tensor(
        [token_ids],
        dtype=torch.long,
        device=device
    )

    generated = []

    forbidden_after_start = [
        special["[BOS]"],
        special["[USER]"]
    ]

    if special["[PAD]"] is not None:
        forbidden_after_start.append(special["[PAD]"])

    for step in range(MAX_NEW_TOKENS):
        context = tokens[:, -block_size:]

        logits, _ = model(context)
        next_logits = logits[:, -1, :]

        # После первого токена не разрешаем модели
        # начинать новые сообщения или диалоги.
        if step > 0:
            next_logits = next_logits.clone()

            for token_id in forbidden_after_start:
                next_logits[:, token_id] = float("-inf")

            next_logits[:, special["[ASSISTANT]"]] = float("-inf")

        next_token = sample_next_token(
            next_logits,
            generated
        )

        token_id = next_token.item()

        if token_id == special["[EOS]"]:
            break

        generated.append(token_id)

        tokens = torch.cat(
            [tokens, next_token],
            dim=1
        )

    answer = tokenizer.decode(
        generated,
        skip_special_tokens=True
    )

    return answer.strip()


def main():
    model, tokenizer, device, special = load_shlepa()

    history = []

    print("=" * 55)
    print("ШЛЁПА 0.3.0 — ДИАЛОГОВАЯ ГЕНЕРАЦИЯ")
    print(" /reset — очистить историю")
    print(" /exit  — выйти")
    print("=" * 55)

    while True:
        try:
            prompt = input("\nТы: ").strip()

            if prompt.lower() in (
                "/exit",
                "exit",
                "выход"
            ):
                print("Шлёпа завершает работу!")
                break

            if prompt.lower() == "/reset":
                history.clear()
                print("История переписки очищена!")
                continue

            if not prompt:
                continue

            answer = generate(
                model,
                tokenizer,
                device,
                special,
                history,
                prompt
            )

            print(f"\nШлёпа: {answer}")

            history.append((prompt, answer))

            # Ограничиваем количество хранимых сообщений.
            history = history[-MAX_HISTORY_MESSAGES:]

        except KeyboardInterrupt:
            print("\nРабота остановлена.")
            break


if __name__ == "__main__":
    main()
