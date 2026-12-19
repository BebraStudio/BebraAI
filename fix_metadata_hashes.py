
from pathlib import Path
from datetime import datetime
import hashlib
import json
import argparse
import re
import os


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "raw" / "pretrain"

HASH_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")


def calculate_hash(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def atomic_write(path, content):
    temporary_path = path.with_name(path.name + ".tmp")

    if temporary_path.exists():
        raise FileExistsError(
            f"Временный файл уже существует: {temporary_path}"
        )

    try:
        with temporary_path.open("xb") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())

        temporary_path.replace(path)

    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def restore_metadata(changes, backup_root):
    errors = []

    for item in reversed(changes):
        metadata_path = item["metadata"]

        try:
            relative_path = metadata_path.relative_to(DATA_DIR)
            backup_path = backup_root / relative_path

            if not backup_path.exists():
                raise FileNotFoundError(
                    f"Нет резервной копии: {backup_path}"
                )

            atomic_write(
                metadata_path,
                backup_path.read_bytes(),
            )

        except Exception as error:
            errors.append(
                f"{metadata_path.name}: {error}"
            )

    return errors


def main():
    parser = argparse.ArgumentParser(
        description="Safe SHA-256 metadata repair"
    )

    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply changes. Without this flag, only preview.",
    )

    args = parser.parse_args()

    print("=" * 65)
    print("SHLEPA AI 0.2.0 — METADATA HASH REPAIR")
    print("=" * 65)

    if not DATA_DIR.exists():
        print("ОШИБКА: папка корпуса не найдена.")
        return

    text_files = sorted(DATA_DIR.rglob("*.txt"))

    if not text_files:
        print("ОШИБКА: TXT-файлы не найдены.")
        return

    changes = []
    errors = []

    print(f"\nНайдено TXT-файлов: {len(text_files)}")
    print("Проверяем все пары TXT + metadata...\n")

    for index, text_path in enumerate(text_files, start=1):
        metadata_path = Path(str(text_path) + ".metadata.json")

        print(f"[{index}/{len(text_files)}] {text_path.name}")

        if not metadata_path.exists():
            errors.append(
                f"{text_path.name}: metadata отсутствует"
            )
            continue

        try:
            original_bytes = metadata_path.read_bytes()

            metadata = json.loads(
                original_bytes.decode("utf-8")
            )

        except Exception as error:
            errors.append(
                f"{text_path.name}: ошибка metadata: {error}"
            )
            continue

        if not isinstance(metadata, dict):
            errors.append(
                f"{text_path.name}: metadata не является JSON-объектом"
            )
            continue

        old_hash = metadata.get("sha256")

        if (
            not isinstance(old_hash, str)
            or not HASH_PATTERN.fullmatch(old_hash)
        ):
            errors.append(
                f"{text_path.name}: старый SHA-256 имеет неверный формат"
            )
            continue

        try:
            new_hash = calculate_hash(text_path)

        except OSError as error:
            errors.append(
                f"{text_path.name}: невозможно прочитать TXT: {error}"
            )
            continue

        if old_hash.lower() != new_hash:
            changes.append({
                "text": text_path,
                "metadata": metadata_path,
                "old_hash": old_hash,
                "new_hash": new_hash,
                "original_bytes": original_bytes,
                "data": metadata,
            })

    print("\n" + "=" * 65)
    print("РЕЗУЛЬТАТ ПРЕДВАРИТЕЛЬНОЙ ПРОВЕРКИ")
    print("=" * 65)

    print(f"Всего TXT:              {len(text_files)}")
    print(f"Требуют исправления:    {len(changes)}")
    print(f"Ошибок структуры:       {len(errors)}")

    if errors:
        print("\nОШИБКИ:")

        for error in errors:
            print("[ERROR]", error)

        print("\nОСТАНОВКА: ничего не изменено.")
        return

    if not changes:
        print("\nВсе хеши уже совпадают.")
        return

    if not args.apply:
        print("\nРЕЖИМ ПРОВЕРКИ: файлы не изменялись.")
        print("Для применения запусти скрипт с --apply.")
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    backup_root = DATA_DIR / f"_metadata_backups_{timestamp}"

    if backup_root.exists():
        print("\nОШИБКА: папка резервной копии уже существует.")
        return

    print("\nПовторно проверяем исходные TXT...")

    for item in changes:
        try:
            current_hash = calculate_hash(item["text"])

        except OSError as error:
            print(f"ОШИБКА чтения {item['text']}: {error}")
            return

        if current_hash != item["new_hash"]:
            print(
                f"ОШИБКА: TXT изменился после проверки: "
                f"{item['text'].name}"
            )
            print("Ничего не изменено.")
            return

    try:
        backup_root.mkdir(parents=True, exist_ok=False)

        for item in changes:
            relative_path = item["metadata"].relative_to(DATA_DIR)
            backup_path = backup_root / relative_path

            backup_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            backup_path.write_bytes(
                item["original_bytes"]
            )

        print(f"Резервные копии созданы: {backup_root}")

    except Exception as error:
        print(f"\nОШИБКА создания резервной копии: {error}")
        print("Исправление отменено.")
        return

    updated_items = []

    try:
        for item in changes:
            metadata = dict(item["data"])
            metadata["sha256"] = item["new_hash"]

            new_content = (
                json.dumps(
                    metadata,
                    ensure_ascii=False,
                    indent=4,
                ) + "\n"
            ).encode("utf-8")

            atomic_write(
                item["metadata"],
                new_content,
            )

            updated_items.append(item)

    except Exception as error:
        print(f"\nОШИБКА обновления: {error}")
        print("Выполняем откат...")

        rollback_errors = restore_metadata(
            updated_items,
            backup_root,
        )

        if rollback_errors:
            print("ОШИБКИ ОТКАТА:")

            for rollback_error in rollback_errors:
                print("[ERROR]", rollback_error)

            print(f"Резервная копия сохранена: {backup_root}")

        else:
            print("Откат успешно завершён.")
            print("Все исходные metadata восстановлены.")

        return

    print("\n" + "=" * 65)
    print("ИСПРАВЛЕНИЕ ЗАВЕРШЕНО")
    print("=" * 65)

    print(f"Обновлено metadata: {len(updated_items)}")
    print("TXT-файлов изменено: 0")
    print(f"Резервная копия: {backup_root}")
    print("\nТеперь можно запускать валидатор.")


if __name__ == "__main__":
    main()
