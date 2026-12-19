from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen
from urllib.parse import urlparse
from datetime import datetime, timezone
from io import BytesIO
import hashlib
import json
import os
import re
import tarfile
import urllib.request
import zipfile
import time

import requests

from tokenizers import Tokenizer


# ==========================================
# SHLEPA AI 0.2.0 — CORPUS DOWNLOADER
# Русскоязычный Pretraining corpus
# ==========================================

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "raw" / "pretrain"
DOWNLOAD_DIR = DATA_DIR / "_downloads"
TOKENIZER_FILE = ROOT / "tokenizer.json"

TARGET_TOKENS = 50_000_000
MAX_DOWNLOAD_SIZE = 100 * 1024 * 1024       # legacy ZIP/TAR sources
MAX_TEXT_SIZE = 5 * 1024 * 1024
MAX_TOTAL_TEXT_SIZE = 3 * 1024 * 1024 * 1024
MAX_FILES = 50_000
TIMEOUT = 90
DOWNLOAD_TIMEOUT = (25, 120)  # connect timeout, read timeout
DOWNLOAD_RETRIES = 10
DOWNLOAD_CHUNK_SIZE = 8 * 1024 * 1024

MIN_TEXT_LENGTH = 100
MIN_CYRILLIC_RATIO = 0.25

CATEGORIES = {
    "language", "general", "math", "programming",
    "science", "history", "geography",
}

# RusLTC уже находится в data/raw/pretrain и повторно не скачивается.
SOURCES = [
    {
        "title": "Russian Public Domain (PleIAs/Russian-PD)",
        "author": "Разные авторы; корпус подготовлен командой PleIAs",
        "url": "https://huggingface.co/datasets/PleIAs/Russian-PD",
        "category": "general",
        "license": "Public Domain (as stated by dataset maintainers; retain provenance)",
        "format": "huggingface_parquet",
        "text_column": "text",
        # Сначала меньшие shards: быстрее проверить соединение и получить первые данные.
        # Каждый файл содержит до 2 000 книг; полный набор занимает около 8.57 GB.
        "files": [
            f"https://huggingface.co/datasets/PleIAs/Russian-PD/resolve/main/russian_pd_{index}.parquet"
            for index in (9, 5, 6, 8, 7, 2, 3, 4, 1)
        ],
        "max_documents": MAX_FILES,
    },
]


def safe_filename(name):
    name = PurePosixPath(name.replace("\\", "/")).name
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name)
    name = name.strip(" .")
    if not name:
        raise ValueError("Некорректное имя файла")
    return name[:150]


def download_bytes(url):
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError("Разрешены только корректные HTTPS-ссылки")

    request = Request(url, headers={"User-Agent": "ShlepaAI-CorpusBuilder/0.2.0"})
    with urlopen(request, timeout=TIMEOUT) as response:
        content_type = response.headers.get("Content-Type", "").lower()
        if "text/html" in content_type:
            raise ValueError("Сервер вернул HTML вместо файла")

        declared_size = response.headers.get("Content-Length")
        if declared_size:
            try:
                if int(declared_size) > MAX_DOWNLOAD_SIZE:
                    raise ValueError("Файл превышает лимит 100 МБ")
            except ValueError as error:
                if "превышает" in str(error):
                    raise
                raise ValueError("Некорректный Content-Length") from error

        chunks = []
        total_size = 0
        while True:
            chunk = response.read(64 * 1024)
            if not chunk:
                break
            total_size += len(chunk)
            if total_size > MAX_DOWNLOAD_SIZE:
                raise ValueError("Файл превышает лимит 100 МБ")
            chunks.append(chunk)

    data = b"".join(chunks)
    if not data:
        raise ValueError("Получен пустой файл")
    return data


def decode_text(data):
    if len(data) > MAX_TEXT_SIZE:
        raise ValueError("Текст превышает лимит 5 МБ")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError("Файл не является корректным UTF-8") from error
    return validate_text(text)


def validate_text(text):
    text = text.strip()
    if not text:
        raise ValueError("Пустой текст")
    if len(text.encode("utf-8")) > MAX_TEXT_SIZE:
        raise ValueError("Текст превышает лимит 5 МБ")
    if "\x00" in text or "\ufffd" in text:
        raise ValueError("Обнаружены повреждённые символы")
    if re.search(r"<!doctype\s+html|<html[\s>]", text, re.IGNORECASE):
        raise ValueError("Обнаружена HTML-страница")
    if len(text) < MIN_TEXT_LENGTH:
        raise ValueError("Текст слишком короткий")
    if not is_russian_text(text):
        raise ValueError("Недостаточно кириллических букв")
    return text


def is_russian_text(text):
    letters = [char for char in text if char.isalpha()]
    if len(letters) < 50:
        return False
    cyrillic = sum(1 for char in letters if "\u0400" <= char <= "\u04FF")
    return cyrillic / len(letters) >= MIN_CYRILLIC_RATIO


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_existing_hashes():
    hashes = set()
    for metadata_file in DATA_DIR.rglob("*.metadata.json"):
        # Старые резервные копии метаданных не нужны для проверки новых файлов.
        if any(part.startswith("_metadata_backups_") for part in metadata_file.parts):
            continue
        try:
            metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
            digest = metadata.get("sha256")
            if isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest):
                hashes.add(digest)
        except (OSError, ValueError, TypeError):
            print(f"Предупреждение: повреждённые метаданные {metadata_file.name}")
    return hashes


def load_tokenizer():
    if not TOKENIZER_FILE.exists():
        raise FileNotFoundError(f"Не найден токенизатор: {TOKENIZER_FILE}")
    tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))
    print(f"Токенизатор загружен: {tokenizer.get_vocab_size():,} токенов в словаре")
    return tokenizer


def count_existing_tokens(tokenizer):
    total = 0
    documents = 0
    for path in sorted(DATA_DIR.rglob("*.txt")):
        if any(part.startswith("_metadata_backups_") for part in path.parts):
            continue
        try:
            text = path.read_text(encoding="utf-8").strip()
            if text:
                total += len(tokenizer.encode(text).ids) + 1  # [EOS]
                documents += 1
        except (OSError, UnicodeError) as error:
            print(f"Предупреждение: не удалось посчитать {path.name}: {error}")
    print(f"Уже в корпусе: {documents:,} документов, {total:,} токенов с [EOS]")
    return total


def atomic_write(path, data):
    temp_path = path.with_name(path.name + ".tmp")
    try:
        with temp_path.open("wb") as file:
            file.write(data)
            file.flush()
        temp_path.replace(path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def save_text(text, source, filename, member_name=None, existing_hashes=None):
    category = source["category"]
    if category not in CATEGORIES:
        raise ValueError(f"Неизвестная категория: {category}")
    text = validate_text(text)

    content_bytes = (text + "\n").encode("utf-8")
    digest = hashlib.sha256(content_bytes).hexdigest()
    if existing_hashes is None:
        existing_hashes = load_existing_hashes()
    if digest in existing_hashes:
        return False

    filename = safe_filename(filename)
    if not filename.lower().endswith(".txt"):
        filename += ".txt"

    folder = DATA_DIR / category
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / filename
    metadata_path = target.with_name(target.name + ".metadata.json")

    if target.exists() or metadata_path.exists():
        stem = target.stem
        suffix = target.suffix
        index = 2
        while target.exists() or metadata_path.exists():
            target = folder / f"{stem}_{index}{suffix}"
            metadata_path = target.with_name(target.name + ".metadata.json")
            index += 1

    metadata = {
        "title": source["title"],
        "author": source["author"],
        "source": source["url"],
        "license": source["license"],
        "category": category,
        "archive_member": member_name,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "characters": len(text),
        "sha256": digest,
        "language_check": "preliminary Cyrillic ratio",
    }
    metadata_bytes = json.dumps(metadata, ensure_ascii=False, indent=4).encode("utf-8")

    atomic_write(target, content_bytes)
    try:
        atomic_write(metadata_path, metadata_bytes)
    except Exception:
        target.unlink(missing_ok=True)
        raise

    existing_hashes.add(digest)
    return True


def process_zip(data, source, existing_hashes):
    saved = 0
    total_size = 0
    count = 0
    with zipfile.ZipFile(BytesIO(data)) as archive:
        for info in archive.infolist():
            if info.is_dir() or not info.filename.lower().endswith(".txt"):
                continue
            unix_mode = info.external_attr >> 16
            if (unix_mode & 0o170000) == 0o120000:
                continue
            count += 1
            if count > MAX_FILES:
                print("Достигнут лимит файлов")
                break
            if info.file_size < 0 or info.file_size > MAX_TEXT_SIZE:
                continue
            total_size += info.file_size
            if total_size > MAX_TOTAL_TEXT_SIZE:
                print("Достигнут лимит общего размера")
                break
            try:
                with archive.open(info) as file:
                    raw = file.read(MAX_TEXT_SIZE + 1)
                text = decode_text(raw)
                if save_text(text, source, safe_filename(info.filename), info.filename, existing_hashes):
                    saved += 1
            except Exception as error:
                print(f"Пропуск {info.filename}: {error}")
    return saved


def process_tar(data, source, existing_hashes):
    saved = 0
    total_size = 0
    count = 0
    with tarfile.open(fileobj=BytesIO(data), mode="r:*") as archive:
        for member in archive:
            if not member.isfile() or not member.name.lower().endswith(".txt"):
                continue
            filename_only = PurePosixPath(member.name.replace("\\", "/")).name
            prefix = source.get("filename_prefix")
            if prefix and not filename_only.upper().startswith(prefix.upper()):
                continue
            count += 1
            if count > MAX_FILES:
                print("Достигнут лимит файлов")
                break
            if member.size < 0 or member.size > MAX_TEXT_SIZE:
                continue
            total_size += member.size
            if total_size > MAX_TOTAL_TEXT_SIZE:
                print("Достигнут лимит общего размера")
                break
            try:
                file_object = archive.extractfile(member)
                if file_object is None:
                    continue
                with file_object:
                    raw = file_object.read(MAX_TEXT_SIZE + 1)
                text = decode_text(raw)
                if save_text(text, source, safe_filename(member.name), member.name, existing_hashes):
                    saved += 1
            except Exception as error:
                print(f"Пропуск {member.name}: {error}")
    return saved


def process_source(source, existing_hashes):
    required = ["title", "author", "url", "category", "license"]
    for field in required:
        if not source.get(field):
            raise ValueError(f"Не заполнено поле: {field}")
    if source["category"] not in CATEGORIES:
        raise ValueError("Неизвестная категория")

    print(f"\nИсточник: {source['title']}")
    print(f"Категория: {source['category']}")
    print(f"Лицензия (заявленная): {source['license']}")
    data = download_bytes(source["url"])
    file_format = source.get("format", "auto")

    if file_format == "auto":
        path = urlparse(source["url"]).path.lower()
        if path.endswith((".tar.gz", ".tgz", ".tar")):
            file_format = "tar"
        elif path.endswith(".zip"):
            file_format = "zip"
        elif path.endswith(".txt"):
            file_format = "txt"
        else:
            raise ValueError("Не удалось определить формат файла")

    if file_format == "txt":
        text = decode_text(data)
        filename = source.get("filename")
        if not filename:
            raise ValueError("Для TXT нужно указать filename")
        return int(save_text(text, source, filename, existing_hashes=existing_hashes))
    if file_format == "zip":
        return process_zip(data, source, existing_hashes)
    if file_format == "tar":
        return process_tar(data, source, existing_hashes)
    raise ValueError(f"Неподдерживаемый формат: {file_format}")


def extract_parquet_text(row, preferred_column):
    value = row.get(preferred_column) if preferred_column else None
    if isinstance(value, str) and value.strip():
        return value
    candidates = ["text", "content", "body", "document", "full_text"]
    for key in candidates:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value
    # Не угадываем по title/author: выбираем самое длинное строковое поле.
    strings = [value for value in row.values() if isinstance(value, str) and len(value.strip()) >= MIN_TEXT_LENGTH]
    if strings:
        return max(strings, key=len)
    raise ValueError(f"Не найдено текстовое поле. Поля строки: {list(row.keys())}")


def make_direct_session():
    """Create a requests session that ignores environment/system proxy settings."""
    session = requests.Session()
    session.trust_env = False
    session.headers.update({
        "User-Agent": "ShlepaAI-CorpusBuilder/0.3.0",
        "Accept-Encoding": "identity",
    })
    return session


def download_resumable(url, target_path, session):
    """Download a large file with HTTP Range resume and persistent .part files."""
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError("Разрешены только корректные HTTPS-ссылки")

    target_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = target_path.with_name(target_path.name + ".part")

    if target_path.exists() and target_path.stat().st_size > 0:
        print(f"Готовый файл уже есть: {target_path.name} ({target_path.stat().st_size:,} байт)")
        return target_path

    last_error = None
    for attempt in range(1, DOWNLOAD_RETRIES + 1):
        offset = partial_path.stat().st_size if partial_path.exists() else 0
        headers = {}
        if offset:
            headers["Range"] = f"bytes={offset}-"
            print(f"Продолжаю {target_path.name} с позиции {offset:,} байт")
        else:
            print(f"Начинаю загрузку {target_path.name}")

        try:
            with session.get(
                url,
                headers=headers,
                stream=True,
                allow_redirects=True,
                timeout=DOWNLOAD_TIMEOUT,
            ) as response:
                if response.status_code == 416:
                    content_range = response.headers.get("Content-Range", "")
                    match = re.search(r"bytes\s+\*/(\d+)", content_range, re.I)
                    if match and partial_path.exists() and partial_path.stat().st_size == int(match.group(1)):
                        partial_path.replace(target_path)
                        print(f"Загрузка уже завершена: {target_path.name}")
                        return target_path
                    partial_path.unlink(missing_ok=True)
                    raise requests.HTTPError("Сервер отклонил Range-запрос; частичный файл сброшен")

                if response.status_code not in (200, 206):
                    response.raise_for_status()
                    raise requests.HTTPError(f"Неожиданный HTTP статус: {response.status_code}")

                content_type = response.headers.get("Content-Type", "").lower()
                if "text/html" in content_type:
                    raise ValueError("Hugging Face вернул HTML вместо Parquet-файла")

                content_range = response.headers.get("Content-Range", "")
                total_size = None
                if response.status_code == 206:
                    match = re.match(r"bytes\s+(\d+)-(\d+)/(\d+|\*)", content_range, re.I)
                    if not match:
                        raise ValueError(f"Некорректный Content-Range: {content_range!r}")
                    range_start = int(match.group(1))
                    if range_start != offset:
                        raise ValueError(
                            f"Сервер вернул диапазон с {range_start:,}, ожидалось {offset:,}"
                        )
                    if match.group(3) != "*":
                        total_size = int(match.group(3))
                    mode = "ab"
                else:
                    # Сервер проигнорировал Range: начинаем файл заново, не дописываем к обрывку.
                    mode = "wb"
                    offset = 0
                    length = response.headers.get("Content-Length")
                    if length and length.isdigit():
                        total_size = int(length)

                downloaded_this_attempt = 0
                last_report = 0
                with partial_path.open(mode) as output:
                    for chunk in response.iter_content(chunk_size=DOWNLOAD_CHUNK_SIZE):
                        if not chunk:
                            continue
                        output.write(chunk)
                        downloaded_this_attempt += len(chunk)
                        current_size = offset + downloaded_this_attempt
                        if current_size - last_report >= 64 * 1024 * 1024:
                            if total_size:
                                percent = current_size * 100 / total_size
                                print(
                                    f"  {target_path.name}: {current_size / (1024**3):.2f} / "
                                    f"{total_size / (1024**3):.2f} GB ({percent:.1f}%)"
                                )
                            else:
                                print(f"  {target_path.name}: {current_size:,} байт получено")
                            last_report = current_size
                    output.flush()

                actual_size = partial_path.stat().st_size
                if total_size is not None and actual_size != total_size:
                    raise requests.ConnectionError(
                        f"Файл получен не полностью: {actual_size:,}/{total_size:,} байт"
                    )
                if actual_size == 0:
                    raise requests.ConnectionError("Сервер вернул пустой файл")

                partial_path.replace(target_path)
                print(f"Загрузка завершена: {target_path.name} ({actual_size / (1024**3):.2f} GB)")
                return target_path

        except (requests.RequestException, OSError, ValueError) as error:
            last_error = error
            if attempt >= DOWNLOAD_RETRIES:
                break
            delay = min(45, 3 * attempt)
            current_size = partial_path.stat().st_size if partial_path.exists() else 0
            print(
                f"Сбой загрузки ({attempt}/{DOWNLOAD_RETRIES}): {error}\n"
                f"Сохранено частично: {current_size:,} байт. Повтор через {delay} сек."
            )
            time.sleep(delay)

    raise RuntimeError(
        f"Не удалось скачать {target_path.name} после {DOWNLOAD_RETRIES} попыток. "
        f"Частичный файл сохранён: {partial_path}. Последняя ошибка: {last_error}"
    )


def load_download_progress():
    progress_path = DOWNLOAD_DIR / "russian_pd_progress.json"
    if not progress_path.exists():
        return set()
    try:
        payload = json.loads(progress_path.read_text(encoding="utf-8"))
        completed = payload.get("completed_shards", [])
        return {int(value) for value in completed}
    except (OSError, ValueError, TypeError):
        print("Предупреждение: файл прогресса Russian-PD повреждён; будет выполнена проверка файлов заново.")
        return set()


def save_download_progress(completed):
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    progress_path = DOWNLOAD_DIR / "russian_pd_progress.json"
    payload = {
        "source": "PleIAs/Russian-PD",
        "completed_shards": sorted(completed),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    atomic_write(
        progress_path,
        json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"),
    )


def process_local_parquet(parquet_path, shard_number, source, existing_hashes, tokenizer, initial_tokens):
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as error:
        raise RuntimeError(
            "Для обработки Parquet нужен pyarrow. Установи его в .venv: "
            ".venv\\Scripts\\python.exe -m pip install pyarrow"
        ) from error

    parquet_file = pq.ParquetFile(str(parquet_path))
    schema = parquet_file.schema_arrow
    names = schema.names
    preferred = source.get("text_column")
    candidates = [preferred, "text", "content", "body", "document", "full_text"]
    text_column = None
    for candidate in candidates:
        if candidate and candidate in names:
            field = schema.field(candidate)
            if pa.types.is_string(field.type) or pa.types.is_large_string(field.type):
                text_column = candidate
                break
    if text_column is None:
        for field in schema:
            if pa.types.is_string(field.type) or pa.types.is_large_string(field.type):
                text_column = field.name
                break
    if text_column is None:
        raise ValueError(f"В Parquet не найдено текстовое поле. Поля: {names}")

    print(
        f"Parquet готов к обработке: {parquet_file.metadata.num_rows:,} строк; "
        f"текстовое поле: {text_column!r}; размер: {parquet_path.stat().st_size / (1024**3):.2f} GB"
    )

    total_tokens = initial_tokens
    saved = 0
    skipped = 0
    seen_rows = 0
    total_text_bytes = 0
    prefix = f"russian_pd_{shard_number}"
    max_documents = int(source.get("max_documents", MAX_FILES))

    stop_processing = False
    for batch in parquet_file.iter_batches(batch_size=8):
        rows = batch.to_pylist()
        for row in rows:
            if total_tokens >= TARGET_TOKENS:
                stop_processing = True
                break
            seen_rows += 1
            if seen_rows > max_documents:
                print("Достигнут лимит документов источника")
                break
            try:
                raw_text = extract_parquet_text(row, text_column)
                text = validate_text(raw_text)
                text_bytes = len(text.encode("utf-8"))
                if total_text_bytes + text_bytes > MAX_TOTAL_TEXT_SIZE:
                    print("Достигнут лимит сохранённого текста 3 ГБ")
                    stop_processing = True
                    break
                token_count = len(tokenizer.encode(text).ids) + 1  # [EOS]
                filename = f"{prefix}_{seen_rows:07d}.txt"
                if save_text(text, source, filename, f"shard:{shard_number}/row:{seen_rows}", existing_hashes):
                    saved += 1
                    total_tokens += token_count
                    total_text_bytes += text_bytes
                if saved and saved % 100 == 0:
                    print(
                        f"Обработано строк: {seen_rows:,}; новых документов: {saved:,}; "
                        f"токенов: {total_tokens:,}/{TARGET_TOKENS:,}"
                    )
            except Exception as error:
                skipped += 1
                if skipped <= 5:
                    print(f"Пропуск строки {seen_rows}: {error}")
        if stop_processing or total_tokens >= TARGET_TOKENS or seen_rows >= max_documents:
            break

    print(
        f"Shard {shard_number}: строк просмотрено {seen_rows:,}; "
        f"новых документов {saved:,}; пропущено строк {skipped:,}; "
        f"токенов в корпусе {total_tokens:,}/{TARGET_TOKENS:,}"
    )
    return saved, total_tokens


def process_huggingface_parquet(source, existing_hashes, tokenizer, initial_tokens):
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    completed = load_download_progress()
    session = make_direct_session()
    total_tokens = initial_tokens
    total_saved = 0

    # URL-ы отсортированы от самого маленького shard к крупным.
    for url in source.get("files", []):
        if total_tokens >= TARGET_TOKENS:
            break
        match = re.search(r"russian_pd_(\d+)\.parquet(?:\?|$)", url)
        if not match:
            raise ValueError(f"Не удалось определить номер shard из URL: {url}")
        shard_number = int(match.group(1))
        if shard_number in completed:
            print(f"Shard {shard_number} уже обработан ранее — пропускаю.")
            continue

        parquet_path = DOWNLOAD_DIR / f"russian_pd_{shard_number}.parquet"
        print(f"\nИсточник: {source['title']} — shard {shard_number}/9")
        print("Режим: прямая HTTPS-загрузка с докачкой HTTP Range.")
        download_resumable(url, parquet_path, session)

        saved, total_tokens = process_local_parquet(
            parquet_path, shard_number, source, existing_hashes, tokenizer, total_tokens
        )
        total_saved += saved
        completed.add(shard_number)
        save_download_progress(completed)

        # После успешной обработки освобождаем место. Прогресс сохраняется отдельно.
        parquet_path.unlink(missing_ok=True)
        partial_path = parquet_path.with_name(parquet_path.name + ".part")
        partial_path.unlink(missing_ok=True)

        if total_tokens >= TARGET_TOKENS:
            break

    session.close()
    print(f"Russian-PD: обработано shards: {len(completed)} из 9")
    return total_saved, total_tokens


def main():
    print("=" * 60)
    print("ШЛЁПА 0.2.0 — ЗАГРУЗЧИК РУССКОЯЗЫЧНОГО КОРПУСА")
    print(f"Цель: {TARGET_TOKENS:,} токенов")
    print("=" * 60)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer()
    total_tokens = count_existing_tokens(tokenizer)
    if total_tokens >= TARGET_TOKENS:
        print("Цель уже достигнута. Новые данные не загружаются.")
        return

    existing_hashes = load_existing_hashes()
    print(f"Найдено существующих SHA-256: {len(existing_hashes):,}")

    total_saved = 0
    for source in SOURCES:
        if total_tokens >= TARGET_TOKENS:
            break
        try:
            if source.get("format") == "huggingface_parquet":
                saved, total_tokens = process_huggingface_parquet(
                    source, existing_hashes, tokenizer, total_tokens
                )
            else:
                saved = process_source(source, existing_hashes)
                total_saved += saved
                # После legacy-источника пересчитываем точное число токенов.
                total_tokens = count_existing_tokens(tokenizer)
            total_saved += saved if source.get("format") == "huggingface_parquet" else 0
        except Exception as error:
            print(f"ОШИБКА источника {source.get('title', '?')}: {error}")

    print("\n" + "=" * 60)
    print("ЗАГРУЗКА ЗАВЕРШЕНА")
    print(f"Новых документов: {total_saved:,}")
    print(f"Токенов в корпусе: {total_tokens:,}/{TARGET_TOKENS:,}")
    print(f"Осталось: {max(0, TARGET_TOKENS - total_tokens):,}")
    print("=" * 60)
    if total_tokens < TARGET_TOKENS:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
