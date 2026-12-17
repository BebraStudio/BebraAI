"""Локальный inference-сервер собственной модели ShlepaAI.

Запускается Electron как дочерний Python-процесс. Обменивается сообщениями
в формате JSON Lines через stdin/stdout; диагностические сообщения идут в stderr.
"""

import json
import sys
from pathlib import Path

import torch

from model import ShlepaAI, ShlepaConfig
from tokenizer import CharacterTokenizer


ROOT = Path(__file__).resolve().parent
CHECKPOINT_PATH = ROOT / "shlepa_checkpoint.pt"
TOKENIZER_PATH = ROOT / "tokenizer.json"
MAX_NEW_TOKENS = 180
TEMPERATURE = 0.85
TOP_K = 20


def load_model():
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Не найден checkpoint модели: {CHECKPOINT_PATH}. "
            "Сначала запусти python ai/train.py."
        )
    if not TOKENIZER_PATH.is_file():
        raise FileNotFoundError(
            f"Не найден токенизатор: {TOKENIZER_PATH}. "
            "Повтори обучение командой python ai/train.py."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True,
    )

    config_data = checkpoint.get("config")
    if not isinstance(config_data, dict):
        raise ValueError("В checkpoint отсутствует конфигурация модели.")

    config = ShlepaConfig()
    for name, value in config_data.items():
        if not hasattr(config, name):
            raise ValueError(f"Неизвестная настройка модели: {name}")
        setattr(config, name, value)

    tokenizer = CharacterTokenizer.load(TOKENIZER_PATH)
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError(
            "Размер словаря токенизатора не совпадает с checkpoint. "
            "Нужно повторно обучить модель и сохранить оба файла вместе."
        )

    model = ShlepaAI(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, tokenizer, config, device


@torch.inference_mode()
def generate_reply(messages, model, tokenizer, config, device):
    if not isinstance(messages, list) or not messages:
        raise ValueError("История сообщений пуста.")

    # Формат строго совпадает с обучающими диалогами в ai/data.txt.
    dialogue_lines = []
    for message in messages[-8:]:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        role = message.get("role")
        if not isinstance(content, str) or not content.strip():
            continue

        speaker = "Пользователь" if role == "user" else "Шлёпа"
        dialogue_lines.append(f"{speaker}: {content.strip()}")

    if not dialogue_lines:
        raise ValueError("В истории нет текста для ответа.")

    # Последняя реплика пользователя уже включена в историю.
    prompt = "\n".join(dialogue_lines) + "\nШлёпа:"
    prompt_ids = tokenizer.encode(prompt)[-config.block_size:]
    if not prompt_ids:
        raise ValueError("Не удалось подготовить запрос для модели.")

    tokens = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated = []

    for _ in range(MAX_NEW_TOKENS):
        context = tokens[:, -config.block_size:]
        logits, _ = model(context)
        logits = logits[:, -1, :] / TEMPERATURE

        if TOP_K > 0:
            values, _ = torch.topk(logits, min(TOP_K, logits.size(-1)))
            logits[logits < values[:, [-1]]] = float("-inf")

        probabilities = torch.softmax(logits, dim=-1)
        next_token = torch.multinomial(probabilities, num_samples=1)
        token_id = int(next_token.item())
        generated.append(token_id)
        tokens = torch.cat((tokens, next_token), dim=1)

        character = tokenizer.decode([token_id])
        # Каждая обучающая реплика занимает одну строку.
        if character == "\n" and generated:
            break

    answer = tokenizer.decode(generated).strip()
    # Не показываем случайно сгенерированную метку следующей роли.
    answer = answer.split("\n", 1)[0].strip()
    if answer.startswith("Шлёпа:"):
        answer = answer[len("Шлёпа:"):].strip()
    if not answer:
        return "Пока не получилось сформулировать ответ. Попробуй спросить иначе."

    return answer

def main():
    try:
        model, tokenizer, config, device = load_model()
    except Exception as error:
        print(f"Не удалось загрузить Шлёпу: {error}", file=sys.stderr, flush=True)
        raise

    print(
        json.dumps({"type": "ready", "device": device}, ensure_ascii=False),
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
                config,
                device,
            )
            response = {"id": request_id, "answer": answer}
        except Exception as error:
            response = {"id": request_id, "error": str(error)}

        print(json.dumps(response, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
