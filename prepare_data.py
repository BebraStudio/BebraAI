import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import torch
from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "raw" / "pretrain"
OUTPUT_DIR = ROOT / "data" / "processed" / "pretrain"
TOKENIZER_FILE = ROOT / "tokenizer.json"

TRAIN_FILE = OUTPUT_DIR / "train.pt"
VAL_FILE = OUTPUT_DIR / "val.pt"
METADATA_FILE = OUTPUT_DIR / "metadata.json"

TARGET_TOKENS = 50_000_000
VAL_RATIO = 0.10
CONTEXT_LENGTH = 128
RANDOM_SEED = 42
MIN_DOCUMENT_CHARS = 100

SPECIAL_TOKENS = [
    "[PAD]", "[UNK]", "[BOS]", "[EOS]", "[USER]", "[ASSISTANT]",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Подготовка русскоязычного Pretraining-корпуса Шлёпы 0.2.0"
    )
    parser.add_argument(
        "--target-tokens", type=int, default=TARGET_TOKENS,
        help=f"Минимальный общий объём train+validation (по умолчанию {TARGET_TOKENS})",
    )
    parser.add_argument(
        "--allow-below-target", action="store_true",
        help="Разрешить подготовку неполного корпуса для тестов. Не использовать для основного обучения.",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Разрешить замену существующих train.pt, val.pt и metadata.json. Перед использованием сохрани резервную копию.",
    )
    return parser.parse_args()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_documents():
    print("\nПоиск документов...")
    files = sorted(
        file for file in DATA_DIR.rglob("*.txt")
        if "_metadata_backups_" not in file.parts
    )
    if not files:
        raise FileNotFoundError(f"В папке {DATA_DIR} не найдены TXT-файлы!")

    documents = []
    seen_hashes = set()
    errors = []

    for file in files:
        metadata_file = Path(str(file) + ".metadata.json")
        try:
            raw_bytes = file.read_bytes()
            actual_hash = sha256_bytes(raw_bytes)
            if not metadata_file.exists():
                errors.append(f"Нет metadata: {file}")
                continue

            metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
            if not isinstance(metadata, dict):
                errors.append(f"Metadata должна быть JSON-объектом: {file}")
                continue
            if metadata.get("sha256") != actual_hash:
                errors.append(f"SHA-256 не совпадает: {file}")
                continue
            if actual_hash in seen_hashes:
                print(f"[ПРОПУСК] Дубликат: {file.name}")
                continue

            text = raw_bytes.decode("utf-8").strip()
            if len(text) < MIN_DOCUMENT_CHARS:
                print(f"[ПРОПУСК] Слишком короткий файл: {file.name}")
                continue

            seen_hashes.add(actual_hash)
            documents.append({
                "text": text,
                "file": str(file.relative_to(DATA_DIR)),
                "sha256": actual_hash,
                "characters": len(text),
                "category": metadata.get("category", "unknown"),
                "license": metadata.get("license", "unknown"),
                "source": metadata.get("source", "unknown"),
                "title": metadata.get("title", "unknown"),
            })
            if len(documents) % 250 == 0:
                print(f"Проверено документов: {len(documents):,}")
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            errors.append(f"{file}: {exc}")

    if errors:
        print("\nОШИБКИ ПРИ ПРОВЕРКЕ:")
        for error in errors[:100]:
            print(f"  - {error}")
        if len(errors) > 100:
            print(f"  ... и ещё {len(errors) - 100} ошибок")
        raise RuntimeError(f"Подготовка остановлена: ошибок: {len(errors)}")
    if len(documents) < 2:
        raise ValueError("Недостаточно документов для разделения!")

    print(f"Успешно проверено документов: {len(documents):,}")
    return documents


def validate_tokenizer(tokenizer):
    vocab_size = tokenizer.get_vocab_size()
    print(f"\nРазмер словаря: {vocab_size:,}")
    for token in SPECIAL_TOKENS:
        token_id = tokenizer.token_to_id(token)
        if token_id is None:
            raise ValueError(f"Отсутствует специальный токен: {token}")
        encoded = tokenizer.encode(token).ids
        if encoded != [token_id]:
            raise ValueError(f"Токен {token} кодируется некорректно: {encoded}")
        print(f"  {token}: {token_id}")
    return vocab_size


def encode_documents(documents, tokenizer, vocab_size):
    eos_id = tokenizer.token_to_id("[EOS]")
    encoded_documents = []
    valid_documents = []
    total_tokens = 0
    print("\nКодирование документов...")

    for index, document in enumerate(documents, start=1):
        ids = tokenizer.encode(document["text"]).ids
        if not ids:
            print(f"[ПРОПУСК] Нет токенов: {document['file']}")
            continue
        if min(ids) < 0 or max(ids) >= vocab_size:
            raise ValueError(f"Некорректные ID токенов: {document['file']}")
        ids.append(eos_id)
        encoded_documents.append(ids)
        valid_documents.append(document)
        total_tokens += len(ids)

        if index % 100 == 0 or index == len(documents):
            print(
                f"Обработано: {index:,}/{len(documents):,}; "
                f"токенов: {total_tokens:,}"
            )

    if len(encoded_documents) < 2:
        raise ValueError("Недостаточно закодированных документов!")
    return encoded_documents, valid_documents, total_tokens


def split_documents(encoded_documents):
    indices = list(range(len(encoded_documents)))
    random.Random(RANDOM_SEED).shuffle(indices)
    val_count = max(1, round(len(indices) * VAL_RATIO))
    if val_count >= len(indices):
        raise ValueError("Validation выборка слишком большая!")

    val_indices_set = set(indices[:val_count])
    train_indices = [i for i in range(len(encoded_documents)) if i not in val_indices_set]
    val_indices = [i for i in range(len(encoded_documents)) if i in val_indices_set]
    train_documents = [encoded_documents[i] for i in train_indices]
    val_documents = [encoded_documents[i] for i in val_indices]
    return train_documents, val_documents, train_indices, val_indices


def pack_documents(documents):
    token_ids = []
    for document in documents:
        token_ids.extend(document)
    return torch.tensor(token_ids, dtype=torch.long)


def save_dataset(train_tensor, val_tensor, metadata):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_temp = TRAIN_FILE.with_name("train.pt.tmp")
    val_temp = VAL_FILE.with_name("val.pt.tmp")
    metadata_temp = METADATA_FILE.with_name("metadata.json.tmp")
    try:
        torch.save(train_tensor, train_temp)
        torch.save(val_tensor, val_temp)
        metadata_temp.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=4), encoding="utf-8"
        )
        train_temp.replace(TRAIN_FILE)
        val_temp.replace(VAL_FILE)
        metadata_temp.replace(METADATA_FILE)
    finally:
        for temp_file in (train_temp, val_temp, metadata_temp):
            if temp_file.exists():
                temp_file.unlink()


def main():
    args = parse_args()
    if args.target_tokens <= 0:
        raise ValueError("--target-tokens должен быть положительным")

    print("=" * 64)
    print("ШЛЁПА 0.2.0 — PRETRAIN DATASET BUILDER")
    print(f"Целевой объём: {args.target_tokens:,} токенов")
    print("=" * 64)

    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Не найдена папка: {DATA_DIR}")
    if not TOKENIZER_FILE.exists():
        raise FileNotFoundError(f"Не найден токенизатор: {TOKENIZER_FILE}")

    existing_outputs = [
        path for path in (TRAIN_FILE, VAL_FILE, METADATA_FILE)
        if path.exists()
    ]
    if existing_outputs and not args.overwrite:
        names = ", ".join(path.name for path in existing_outputs)
        raise FileExistsError(
            f"Уже существуют обработанные файлы: {names}. "
            "Они не будут перезаписаны. Сохрани резервную копию "
            "и повтори запуск с --overwrite, если замена действительно нужна."
        )

    tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))
    vocab_size = validate_tokenizer(tokenizer)
    print(f"Длина контекста: {CONTEXT_LENGTH}")

    documents = load_documents()
    encoded_documents, valid_documents, total_tokens = encode_documents(
        documents, tokenizer, vocab_size
    )

    print(f"\nОбщий объём корпуса: {total_tokens:,}/{args.target_tokens:,} токенов")
    if total_tokens < args.target_tokens and not args.allow_below_target:
        missing = args.target_tokens - total_tokens
        progress = total_tokens / args.target_tokens * 100
        raise RuntimeError(
            f"Корпус пока не достиг цели: {progress:.3f}%. "
            f"Не хватает {missing:,} токенов.\n"
            "Данные не сохранены и предыдущие processed-файлы не изменены. "
            "Для тестовой подготовки неполного корпуса используй --allow-below-target."
        )

    train_documents, val_documents, train_indices, val_indices = split_documents(
        encoded_documents
    )
    train_tensor = pack_documents(train_documents)
    val_tensor = pack_documents(val_documents)

    if len(train_tensor) <= CONTEXT_LENGTH:
        raise ValueError("Слишком мало обучающих токенов!")
    if len(val_tensor) <= CONTEXT_LENGTH:
        raise ValueError("Слишком мало проверочных токенов!")

    eos_id = tokenizer.token_to_id("[EOS]")
    train_eos = (train_tensor == eos_id).sum().item()
    val_eos = (val_tensor == eos_id).sum().item()
    if train_eos != len(train_documents):
        raise RuntimeError("Количество EOS не совпадает с количеством train-документов!")
    if val_eos != len(val_documents):
        raise RuntimeError("Количество EOS не совпадает с количеством val-документов!")

    category_counts = Counter(doc["category"] for doc in valid_documents)
    license_counts = Counter(doc["license"] for doc in valid_documents)
    metadata = {
        "version": "0.2.0",
        "dataset": "Russian-only pretraining corpus",
        "target_tokens": args.target_tokens,
        "target_reached": total_tokens >= args.target_tokens,
        "source_documents": len(valid_documents),
        "train_documents": len(train_documents),
        "val_documents": len(val_documents),
        "vocab_size": vocab_size,
        "tokenizer_sha256": sha256_bytes(TOKENIZER_FILE.read_bytes()),
        "total_tokens": total_tokens,
        "train_tokens": len(train_tensor),
        "val_tokens": len(val_tensor),
        "train_eos": train_eos,
        "val_eos": val_eos,
        "context_length": CONTEXT_LENGTH,
        "validation_ratio": VAL_RATIO,
        "random_seed": RANDOM_SEED,
        "category_document_counts": dict(sorted(category_counts.items())),
        "license_document_counts": dict(sorted(license_counts.items())),
        "train_files": [valid_documents[i]["file"] for i in train_indices],
        "val_files": [valid_documents[i]["file"] for i in val_indices],
    }

    save_dataset(train_tensor, val_tensor, metadata)

    print("\n" + "=" * 64)
    print("ПОДГОТОВКА ЗАВЕРШЕНА")
    print("=" * 64)
    print(f"Документов всего:        {len(valid_documents):,}")
    print(f"Документов для обучения: {len(train_documents):,}")
    print(f"Документов для проверки: {len(val_documents):,}")
    print(f"Всего токенов:           {total_tokens:,}")
    print(f"Обучающих токенов:       {len(train_tensor):,}")
    print(f"Проверочных токенов:     {len(val_tensor):,}")
    print(f"EOS train/val:           {train_eos:,}/{val_eos:,}")
    print(f"Размер словаря:          {vocab_size:,}")
    print(f"Файлы сохранены в:       {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
