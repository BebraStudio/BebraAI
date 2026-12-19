
import torch
from tokenizers import Tokenizer

from ai_v2.model import ShlepaAI, ShlepaConfig


ROOT = __import__("pathlib").Path(__file__).resolve().parent

TOKENIZER_FILE = ROOT / "tokenizer.json"
TRAIN_FILE = ROOT / "data" / "processed" / "pretrain" / "train.pt"


def main():
    print("=" * 55)
    print("ПРОВЕРКА МОЗГА ШЛЁПЫ 0.2.0")
    print("=" * 55)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if not TOKENIZER_FILE.exists():
        raise FileNotFoundError("Не найден tokenizer.json!")

    if not TRAIN_FILE.exists():
        raise FileNotFoundError("Не найден train.pt!")

    tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))
    vocab_size = tokenizer.get_vocab_size()

    config = ShlepaConfig(vocab_size=vocab_size)

    model = ShlepaAI(config).to(device)

    print(f"Устройство: {device}")

    if device.type == "cuda":
        print(f"Видеокарта: {torch.cuda.get_device_name(0)}")

    print(f"Размер словаря: {vocab_size:,}")
    print(f"Параметров модели: {model.count_parameters():,}")

    # Загружаем настоящий обучающий корпус
    train_data = torch.load(
        TRAIN_FILE,
        map_location="cpu",
        weights_only=True,
    )

    print(f"Обучающих токенов: {len(train_data):,}")

    if train_data.dtype != torch.long:
        raise TypeError("Тензор train.pt должен иметь dtype torch.long!")

    if train_data.min().item() < 0:
        raise ValueError("Обнаружены отрицательные ID токенов!")

    if train_data.max().item() >= vocab_size:
        raise ValueError("В датасете есть ID вне словаря токенизатора!")

    print("Проверка ID токенов: пройдена!")

    # Создаём настоящий тестовый пример
    seq_len = config.block_size
    tokens = train_data[:seq_len].unsqueeze(0)
    targets = train_data[1:seq_len + 1].unsqueeze(0)

    tokens = tokens.to(device)
    targets = targets.to(device)

    # Прямой проход
    model.train()

    logits, loss = model(tokens, targets)

    print(f"Размер выходных данных: {tuple(logits.shape)}")
    print(f"Начальная ошибка: {loss.item():.4f}")

    # Обратное распространение
    loss.backward()

    print("Обратное распространение градиентов: работает!")

    # Проверяем, что градиенты существуют и конечны
    gradients_ok = all(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all().item()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    if not gradients_ok:
        raise RuntimeError("Обнаружены некорректные градиенты!")

    print("Проверка градиентов: пройдена!")

    print("\n" + "=" * 55)
    print("МОЗГ ШЛЁПЫ УСПЕШНО ПРОШЁЛ ПРОВЕРКУ!")
    print("=" * 55)


if __name__ == "__main__":
    main()
