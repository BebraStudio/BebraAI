
from pathlib import Path
import hashlib
import json
import re
from collections import Counter, defaultdict


# ============================================================
# Shlepa AI 0.2.0 — Dataset Validator
# Только проверка. Файлы не изменяются и не удаляются.
# ============================================================

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "raw" / "pretrain"

MIN_TEXT_LENGTH = 100
MIN_CYRILLIC_RATIO = 0.25
MIN_LETTERS_FOR_LANGUAGE_CHECK = 50

REQUIRED_METADATA_FIELDS = (
    "title",
    "author",
    "source",
    "license",
    "category",
    "sha256",
)

SHA256_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")

HTML_PATTERN = re.compile(
    r"<\s*(html|head|body|script|style|div|p|br|table)\b",
    re.IGNORECASE,
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def cyrillic_ratio(text: str) -> tuple[float, int]:
    letters = [char for char in text if char.isalpha()]

    if not letters:
        return 0.0, 0

    cyrillic = sum(
        1 for char in letters
        if "\u0400" <= char <= "\u04FF"
    )

    return cyrillic / len(letters), len(letters)


def load_metadata(metadata_path: Path):
    try:
        with metadata_path.open("r", encoding="utf-8") as file:
            metadata = json.load(file)

    except UnicodeDecodeError:
        return None, "Неправильная кодировка UTF-8"

    except json.JSONDecodeError as error:
        return None, f"Ошибка JSON: {error}"

    except OSError as error:
        return None, f"Ошибка чтения: {error}"

    if not isinstance(metadata, dict):
        return None, "Метаданные должны быть JSON-объектом"

    return metadata, None


def validate_dataset():
    print("=" * 65)
    print("       SHLEPA AI 0.2.0 — DATASET VALIDATION")
    print("=" * 65)

    if not DATA_DIR.is_dir():
        print(f"\nОШИБКА: папка корпуса не найдена:\n{DATA_DIR}")
        return

    text_files = sorted(DATA_DIR.rglob("*.txt"))

    if not text_files:
        print("\nОШИБКА: TXT-файлы не найдены.")
        return

    print(f"\nПапка корпуса: {DATA_DIR}")
    print(f"Найдено текстовых файлов: {len(text_files)}")
    print("\nНачинаем проверку...\n")

    errors = []
    warnings = []

    categories = Counter()
    hashes = defaultdict(list)

    total_chars = 0
    valid_texts = 0
    valid_metadata = 0
    documents_with_errors = 0
    documents_with_warnings = 0

    for index, text_path in enumerate(text_files, start=1):
        relative_path = text_path.relative_to(DATA_DIR)

        print(f"[{index}/{len(text_files)}] {relative_path}")

        error_count_before = len(errors)
        warning_count_before = len(warnings)

        # ----------------------------------------------------
        # 1. Проверка текста
        # ----------------------------------------------------

        try:
            raw_bytes = text_path.read_bytes()
            text = raw_bytes.decode("utf-8")

        except UnicodeDecodeError:
            errors.append(
                f"{relative_path}: неправильная кодировка UTF-8"
            )
            documents_with_errors += 1
            continue

        except OSError as error:
            errors.append(
                f"{relative_path}: ошибка чтения: {error}"
            )
            documents_with_errors += 1
            continue

        text_hash = sha256_bytes(raw_bytes)
        hashes[text_hash].append(relative_path)

        total_chars += len(text)
        valid_texts += 1

        if not text.strip():
            errors.append(f"{relative_path}: пустой текст")

        if len(text.strip()) < MIN_TEXT_LENGTH:
            warnings.append(
                f"{relative_path}: короткий текст "
                f"({len(text.strip())} символов)"
            )

        if "\ufffd" in text:
            warnings.append(
                f"{relative_path}: обнаружен символ замены"
            )

        if "\x00" in text:
            errors.append(
                f"{relative_path}: обнаружен нулевой байт"
            )

        ratio, letter_count = cyrillic_ratio(text)

        if letter_count >= MIN_LETTERS_FOR_LANGUAGE_CHECK:
            if ratio < MIN_CYRILLIC_RATIO:
                warnings.append(
                    f"{relative_path}: мало кириллицы "
                    f"({ratio:.1%})"
                )
        else:
            warnings.append(
                f"{relative_path}: слишком мало букв "
                f"для надёжной проверки языка ({letter_count})"
            )

        if HTML_PATTERN.search(text):
            warnings.append(
                f"{relative_path}: возможно, присутствует HTML"
            )

        # ----------------------------------------------------
        # 2. Проверка метаданных
        # ----------------------------------------------------

        metadata_path = Path(str(text_path) + ".metadata.json")

        if not metadata_path.is_file():
            errors.append(
                f"{relative_path}: отсутствует файл метаданных"
            )

        else:
            metadata, metadata_error = load_metadata(metadata_path)

            if metadata_error:
                errors.append(
                    f"{relative_path}: {metadata_error}"
                )

            else:
                valid_metadata += 1

                # Обязательные поля
                for field in REQUIRED_METADATA_FIELDS:
                    value = metadata.get(field)

                    if not isinstance(value, str) or not value.strip():
                        errors.append(
                            f"{relative_path}: отсутствует или неверно "
                            f"заполнено поле metadata '{field}'"
                        )

                # Источник
                source = metadata.get("source")

                if isinstance(source, str) and source.strip():
                    if not source.startswith("https://"):
                        warnings.append(
                            f"{relative_path}: источник не начинается "
                            f"с https://"
                        )

                # Категория
                category = metadata.get("category")

                if isinstance(category, str) and category.strip():
                    categories[category] += 1
                else:
                    warnings.append(
                        f"{relative_path}: неизвестная категория"
                    )

                # SHA-256
                stored_hash = metadata.get("sha256")

                if isinstance(stored_hash, str):
                    if not SHA256_PATTERN.fullmatch(stored_hash):
                        errors.append(
                            f"{relative_path}: неверный формат SHA-256"
                        )
                    elif stored_hash.lower() != text_hash:
                        errors.append(
                            f"{relative_path}: SHA-256 не совпадает "
                            f"с содержимым файла"
                        )

        if len(errors) > error_count_before:
            documents_with_errors += 1

        if len(warnings) > warning_count_before:
            documents_with_warnings += 1

    # --------------------------------------------------------
    # 3. Поиск точных дубликатов
    # --------------------------------------------------------

    duplicate_groups = [
        paths for paths in hashes.values()
        if len(paths) > 1
    ]

    for group in duplicate_groups:
        names = ", ".join(str(path) for path in group)

        warnings.append(
            f"Точный дубликат текста: {names}"
        )

    # --------------------------------------------------------
    # 4. Итоговый отчёт
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("                    РЕЗУЛЬТАТЫ")
    print("=" * 65)

    print(f"Всего TXT-файлов:             {len(text_files)}")
    print(f"Прочитано корректно:          {valid_texts}")
    print(f"Проверено metadata:           {valid_metadata}")
    print(f"Документов с ошибками:        {documents_with_errors}")
    print(f"Документов с предупреждениями:{documents_with_warnings:>8}")
    print(f"Общий объём текста:           {total_chars:,} символов")
    print(f"Уникальных SHA-256:           {len(hashes)}")
    print(f"Групп точных дубликатов:      {len(duplicate_groups)}")

    print("\nДокументы по категориям:")

    if categories:
        for category, count in sorted(categories.items()):
            print(f"  {category}: {count}")
    else:
        print("  Категории не найдены.")

    print(f"\nОшибок: {len(errors)}")
    print(f"Предупреждений: {len(warnings)}")

    if errors:
        print("\n" + "-" * 65)
        print("ОШИБКИ:")

        for error in errors:
            print(f"  [ERROR] {error}")

    if warnings:
        print("\n" + "-" * 65)
        print("ПРЕДУПРЕЖДЕНИЯ:")

        for warning in warnings:
            print(f"  [WARNING] {warning}")

    print("\n" + "=" * 65)

    if errors:
        print("РЕЗУЛЬТАТ: ОБНАРУЖЕНЫ ОШИБКИ.")
        print("Сначала нужно разобраться с ними.")

    elif warnings:
        print("РЕЗУЛЬТАТ: ЕСТЬ ПРЕДУПРЕЖДЕНИЯ.")
        print("Проверь их перед подготовкой датасета.")

    else:
        print("РЕЗУЛЬТАТ: ВСЕ БАЗОВЫЕ ПРОВЕРКИ ПРОЙДЕНЫ!")

    print("=" * 65)
    print("\nПроверка завершена. Исходные файлы не изменялись.")


if __name__ == "__main__":
    validate_dataset()
