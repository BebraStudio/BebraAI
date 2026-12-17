"""Обучение языковой модели Шлёпа на собственном текстовом корпусе.

Запуск из корня проекта:
    python ai/train.py

Перед запуском положите обучающие тексты в ai/data.txt (UTF-8).
"""

import math
import random
from pathlib import Path

import torch

from model import ShlepaAI, ShlepaConfig
from tokenizer import CharacterTokenizer


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data.txt"
TOKENIZER_PATH = ROOT / "tokenizer.json"
CHECKPOINT_PATH = ROOT / "shlepa_checkpoint.pt"

BATCH_SIZE = 16
MAX_STEPS = 1000
EVAL_INTERVAL = 100
EVAL_BATCHES = 20
LEARNING_RATE = 3e-4


def get_batch(data, batch_size, block_size, device):
    """Создаёт пары последовательностей: следующий символ — цель."""
    max_start = len(data) - block_size - 1
    if max_start <= 0:
        raise ValueError(
            f"Для block_size={block_size} нужно минимум "
            f"{block_size + 2} токенов в наборе."
        )

    starts = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in starts])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in starts])

    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, config, device):
    model.eval()
    result = {}

    for name, data in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(EVAL_BATCHES)

        for index in range(EVAL_BATCHES):
            x, y = get_batch(data, BATCH_SIZE, config.block_size, device)
            _, loss = model(x, y)
            losses[index] = loss.item()

        result[name] = losses.mean().item()

    model.train()
    return result


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Не найден файл {DATA_PATH}. Создайте ai/data.txt "
            "и добавьте туда обучающие тексты в кодировке UTF-8."
        )

    text = DATA_PATH.read_text(encoding="utf-8")
    if len(text) < 300:
        raise ValueError(
            "В ai/data.txt пока слишком мало текста. "
            "Добавьте хотя бы несколько тысяч символов для первого эксперимента."
        )

    tokenizer = CharacterTokenizer.from_text(text)

    # Делим корпус по абзацам, а не отрезаем последние 10% текста.
    # Так диалоги из конца файла тоже попадают в обучающую выборку.
    paragraphs = [part.strip() for part in text.split("\\n\\n") if part.strip()]
    if len(paragraphs) < 2:
        raise ValueError("Для разделения на обучение и проверку нужно минимум два абзаца.")

    random.Random(42).shuffle(paragraphs)
    val_count = max(1, int(len(paragraphs) * 0.1))
    val_paragraphs = paragraphs[:val_count]
    train_paragraphs = paragraphs[val_count:]

    train_text = "\\n\\n".join(train_paragraphs)
    val_text = "\\n\\n".join(val_paragraphs)
    train_data = torch.tensor(tokenizer.encode(train_text), dtype=torch.long)
    val_data = torch.tensor(tokenizer.encode(val_text), dtype=torch.long)

    config = ShlepaConfig()
    config.vocab_size = tokenizer.vocab_size

    if len(train_data) <= config.block_size + 1:
        raise ValueError("Обучающего текста недостаточно для выбранного block_size.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Устройство: {device}")
    if device == "cuda":
        print(f"Видеокарта: {torch.cuda.get_device_name(0)}")

    print(f"Символов в корпусе: {len(text):,}")
    print(f"Размер словаря: {tokenizer.vocab_size}")
    print(f"Абзацев для обучения: {len(train_paragraphs):,}")
    print(f"Абзацев для проверки: {len(val_paragraphs):,}")
    print(f"Токенов для обучения: {len(train_data):,}")
    print(f"Токенов для проверки: {len(val_data):,}")

    tokenizer.save(TOKENIZER_PATH)

    model = ShlepaAI(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    print(f"Параметров модели: {sum(p.numel() for p in model.parameters()):,}")
    print("Начинаем обучение Шлёпы...")

    for step in range(1, MAX_STEPS + 1):
        if step == 1 or step % EVAL_INTERVAL == 0:
            losses = estimate_loss(
                model, train_data, val_data, config, device
            )
            print(
                f"Шаг {step:4d}/{MAX_STEPS} | "
                f"train loss: {losses['train']:.4f} | "
                f"val loss: {losses['val']:.4f}"
            )

        x, y = get_batch(train_data, BATCH_SIZE, config.block_size, device)

        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": {
            "vocab_size": config.vocab_size,
            "block_size": config.block_size,
            "n_embd": config.n_embd,
            "n_head": config.n_head,
            "n_layer": config.n_layer,
            "dropout": config.dropout,
        },
        "training_steps": MAX_STEPS,
    }

    torch.save(checkpoint, CHECKPOINT_PATH)
    print(f"Обучение завершено. Модель сохранена: {CHECKPOINT_PATH}")
    print(f"Словарь сохранён: {TOKENIZER_PATH}")


if __name__ == "__main__":
    main()
