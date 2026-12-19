
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.normalizers import NFC


ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data" / "raw" / "pretrain"
OUTPUT_FILE = ROOT / "tokenizer.json"

VOCAB_SIZE = 8192

SPECIAL_TOKENS = [
    "[PAD]",
    "[UNK]",
    "[BOS]",
    "[EOS]",
    "[USER]",
    "[ASSISTANT]",
]


def main():
    files = sorted(DATA_DIR.rglob("*.txt"))

    if not files:
        raise FileNotFoundError(
            f"В папке {DATA_DIR} нет текстовых файлов!"
        )

    print("ШЛЁПА 0.2.0 — обучение BPE-токенизатора")
    print(f"Найдено файлов: {len(files)}")

    valid_files = []
    total_chars = 0

    for file in files:
        text = file.read_text(encoding="utf-8")

        if not text.strip():
            print(f"  Пропускаем пустой файл: {file.name}")
            continue

        valid_files.append(file)
        total_chars += len(text)

        print(f"  {file.name}: {len(text):,} символов")

    if not valid_files or total_chars == 0:
        raise ValueError("Корпус пустой!")

    print(f"\nВсего символов: {total_chars:,}")
    print(f"Целевой размер словаря: {VOCAB_SIZE}")

    tokenizer = Tokenizer(
        BPE(unk_token="[UNK]")
    )

    tokenizer.normalizer = NFC()
    tokenizer.pre_tokenizer = ByteLevel(
        add_prefix_space=False
    )
    tokenizer.decoder = ByteLevelDecoder()

    trainer = BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=True,
    )

    print("\nНачинаем обучение токенизатора...")

    tokenizer.train(
        files=[str(file) for file in valid_files],
        trainer=trainer,
    )

    actual_vocab_size = tokenizer.get_vocab_size()

    if actual_vocab_size != VOCAB_SIZE:
        raise RuntimeError(
            f"Неверный размер словаря: {actual_vocab_size}. "
            f"Ожидалось: {VOCAB_SIZE}"
        )

    print("\nПроверяем специальные токены...")

    for expected_id, token in enumerate(SPECIAL_TOKENS):
        actual_id = tokenizer.token_to_id(token)

        if actual_id != expected_id:
            raise RuntimeError(
                f"Неверный ID токена {token}: "
                f"ожидался {expected_id}, получен {actual_id}"
            )

        encoded_token = tokenizer.encode(
            token,
            add_special_tokens=False,
        )

        if encoded_token.ids != [expected_id]:
            raise RuntimeError(
                f"Токен {token} кодируется неправильно!"
            )

    print("Все специальные токены проверены!")

    test_texts = [
        "Привет! Я Шлёпа — русскоязычная нейросеть.",
        "Проверка русского текста: Ёжик, съешь ещё этих мягких булочек.",
        "Unicode: 😀 🚀 Привет, мир!",
    ]

    print("\nПроверка токенизатора:")

    for test_text in test_texts:
        encoded = tokenizer.encode(test_text)
        decoded = tokenizer.decode(encoded.ids)

        print(f"\nИсходный текст: {test_text}")
        print(f"Количество токенов: {len(encoded.ids)}")
        print(f"После декодирования: {decoded}")

        if decoded != test_text:
            raise RuntimeError(
                f"Ошибка roundtrip-проверки!\n"
                f"Ожидалось: {test_text}\n"
                f"Получено: {decoded}"
            )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp_file = OUTPUT_FILE.with_suffix(".json.tmp")

    tokenizer.save(str(temp_file))
    temp_file.replace(OUTPUT_FILE)

    print("\nОбучение завершено!")
    print(f"Размер словаря: {actual_vocab_size}")
    print(f"Токенизатор сохранён: {OUTPUT_FILE}")
    print("Все проверки пройдены!")


if __name__ == "__main__":
    main()
