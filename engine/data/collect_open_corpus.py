"""Collect Russian text from direct-download corpora (no MediaWiki API).

Sources:
- UD Russian-Taiga CoNLL-U files (CC BY-SA 4.0).
- RusLTC plain-text archive (CC BY-SA; translation-studies corpus).

All downloaded text is stored locally with source and license metadata.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

USER_AGENT = "BebraAI-OpenCorpus/0.1 (educational research project)"
DEFAULT_OUTPUT = Path("data/pretrain/open_collected")
RUSLTC_URL = "https://rus-ltc.org/static/download/rltc.tar.gz"
TAIGA_BASE = "https://raw.githubusercontent.com/UniversalDependencies/UD_Russian-Taiga/master/"
TAIGA_FILES = [
    "ru_taiga-ud-train-a.conllu",
    "ru_taiga-ud-train-b.conllu",
    "ru_taiga-ud-train-c.conllu",
    "ru_taiga-ud-train-d.conllu",
    "ru_taiga-ud-train-e.conllu",
    "ru_taiga-ud-dev.conllu",
    "ru_taiga-ud-test.conllu",
]
SOURCES = {
    "rusltc": {
        "name": "Russian Learner Translator Corpus (RusLTC)",
        "license": "Creative Commons Attribution-ShareAlike (CC BY-SA)",
        "attribution": "Kunilovskaya, M. & Kutuzov, A. (2014), Russian Learner Translator Corpus.",
        "url": RUSLTC_URL,
    },
    "taiga": {
        "name": "Universal Dependencies Russian-Taiga",
        "license": "CC BY-SA 4.0",
        "attribution": "UD Russian-Taiga contributors: Olga Lyashevskaya, Olga Rudina, Natalia Vlasova, Anna Zhuravleva.",
        "url": "https://github.com/UniversalDependencies/UD_Russian-Taiga",
    },
}


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def is_russian_text(text: str, minimum_ratio: float = 0.25) -> bool:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    cyrillic = sum(("А" <= c <= "я") or c in "Ёё" for c in letters)
    return cyrillic / len(letters) >= minimum_ratio


def text_hash(text: str) -> str:
    canonical = re.sub(r"\s+", " ", text).casefold().strip()
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def download(url: str, timeout: int = 30, retries: int = 2, max_bytes: int = 512 * 1024 * 1024) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                chunks: list[bytes] = []
                total = 0
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValueError(f"Download exceeds safety limit ({max_bytes} bytes): {url}")
                    chunks.append(chunk)
                return b"".join(chunks)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last_error = exc
            if attempt + 1 < retries:
                wait = min(5 * (2 ** attempt), 30)
                print(f"  download error; retrying in {wait}s: {exc}")
                time.sleep(wait)
    raise RuntimeError(f"Could not download {url}: {last_error}") from last_error


def parse_conllu_documents(raw: str, sentences_per_document: int = 100) -> list[str]:
    """Use original # text metadata, not reconstructed token columns."""
    sentences: list[str] = []
    for line in raw.splitlines():
        if line.startswith("# text = "):
            sentence = normalize_text(line[len("# text = "):])
            if sentence:
                sentences.append(sentence)
    return [
        normalize_text("\n".join(sentences[i:i + sentences_per_document]))
        for i in range(0, len(sentences), sentences_per_document)
    ]


def _safe_stem(value: str) -> str:
    stem = re.sub(r"[^0-9A-Za-zА-Яа-яЁё_-]+", "_", value).strip("_")
    return (stem or "document")[:80]


def _load_existing_hashes(root: Path) -> set[str]:
    hashes: set[str] = set()
    if not root.exists():
        return hashes
    for path in root.rglob("*.txt"):
        try:
            hashes.add(text_hash(path.read_text(encoding="utf-8")))
        except (OSError, UnicodeError):
            continue
    return hashes


def collect(
    output: Path = DEFAULT_OUTPUT,
    max_docs: int = 5000,
    min_chars: int = 300,
    timeout: int = 30,
    retries: int = 2,
    include_rusltc: bool = True,
    include_taiga: bool = True,
) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    root = output.parent
    manifest_path = output / "manifest_open.jsonl"
    manifest: dict[str, dict[str, Any]] = {}
    if manifest_path.exists():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
                manifest[item["key"]] = item
            except (json.JSONDecodeError, KeyError, TypeError):
                continue

    known_hashes = _load_existing_hashes(root)
    stats: dict[str, Any] = {
        "downloaded": 0, "duplicates": 0, "rejected": 0,
        "rejection_reasons": {"empty": 0, "too_short": 0, "non_russian": 0},
        "accepted_characters": 0, "source_stats": {},
    }

    def save_document(source_id: str, title: str, text: str, source_url: str,
                      license_name: str, attribution: str) -> bool:
        body = normalize_text(text)
        reason = None
        if not body:
            reason = "empty"
        elif len(body) < min_chars:
            reason = "too_short"
        elif not is_russian_text(body):
            reason = "non_russian"
        if reason:
            stats["rejected"] += 1
            stats["rejection_reasons"][reason] += 1
            source_stats["rejected"] += 1
            source_stats["rejection_reasons"][reason] += 1
            return False
        digest = text_hash(body)
        if digest in known_hashes:
            stats["duplicates"] += 1
            source_stats["duplicates"] += 1
            return False
        if stats["downloaded"] >= max_docs:
            return False
        known_hashes.add(digest)
        key = f"{source_id}:{digest[:16]}"
        filename = f"{source_id}_{digest[:16]}.txt"
        (output / filename).write_text(body + "\n", encoding="utf-8")
        item = {
            "key": key, "title": title, "file": filename, "sha256": digest,
            "characters": len(body), "source": SOURCES[source_id]["name"],
            "source_url": source_url, "license": license_name,
            "attribution": attribution, "license_review_required": True,
        }
        manifest[key] = item
        stats["downloaded"] += 1
        stats["accepted_characters"] += len(body)
        source_stats["downloaded"] += 1
        source_stats["accepted_characters"] += len(body)
        return True

    if include_taiga and stats["downloaded"] < max_docs:
        source_id = "taiga"
        meta = SOURCES[source_id]
        source_stats = {"downloaded": 0, "accepted_characters": 0, "duplicates": 0,
                        "rejected": 0, "rejection_reasons": {"empty": 0, "too_short": 0, "non_russian": 0}}
        print(f"\nSource: {meta['name']}")
        for filename in TAIGA_FILES:
            if stats["downloaded"] >= max_docs:
                break
            url = TAIGA_BASE + filename
            print(f"  Download: {filename}")
            try:
                raw = download(url, timeout, retries, max_bytes=64 * 1024 * 1024)
                content = raw.decode("utf-8-sig")
            except (RuntimeError, UnicodeError, ValueError) as exc:
                print(f"  Warning: skipped {filename}: {exc}")
                continue
            docs = parse_conllu_documents(content)
            for index, document in enumerate(docs, 1):
                if stats["downloaded"] >= max_docs:
                    break
                save_document(source_id, f"{filename} part {index}", document, url,
                              meta["license"], meta["attribution"])
        stats["source_stats"][source_id] = source_stats

    if include_rusltc and stats["downloaded"] < max_docs:
        source_id = "rusltc"
        meta = SOURCES[source_id]
        source_stats = {"downloaded": 0, "accepted_characters": 0, "duplicates": 0,
                        "rejected": 0, "rejection_reasons": {"empty": 0, "too_short": 0, "non_russian": 0}}
        print(f"\nSource: {meta['name']}")
        try:
            archive = download(RUSLTC_URL, timeout, retries)
            with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
                members = [m for m in tar.getmembers()
                           if m.isfile() and Path(m.name).name.startswith("RU_")
                           and Path(m.name).name.endswith(".txt")
                           and not Path(m.name).name.endswith(".head.txt")]
                print(f"  Russian text files in archive: {len(members)}")
                for member in members:
                    if stats["downloaded"] >= max_docs:
                        break
                    extracted = tar.extractfile(member)
                    if extracted is None:
                        continue
                    raw = extracted.read()
                    try:
                        body = raw.decode("utf-8-sig")
                    except UnicodeError:
                        body = raw.decode("cp1251", errors="replace")
                    save_document(source_id, Path(member.name).name, body, RUSLTC_URL,
                                  meta["license"], meta["attribution"])
        except (RuntimeError, tarfile.TarError, OSError, ValueError) as exc:
            print(f"  Warning: RusLTC archive skipped: {exc}")
        stats["source_stats"][source_id] = source_stats

    manifest_path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n"
                for _, item in sorted(manifest.items())),
        encoding="utf-8",
    )
    stats["manifest_entries"] = len(manifest)
    stats["total_characters_in_open_manifest"] = sum(
        item["characters"] for item in manifest.values()
        if (output / item["file"]).exists()
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Russian text from direct-download open corpora")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-docs", type=int, default=5000)
    parser.add_argument("--min-chars", type=int, default=300)
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--skip-rusltc", action="store_true")
    parser.add_argument("--skip-taiga", action="store_true")
    args = parser.parse_args()
    if min(args.max_docs, args.min_chars, args.timeout, args.retries) < 1:
        parser.error("all numeric limits must be positive")
    stats = collect(args.output, args.max_docs, args.min_chars, args.timeout,
                    args.retries, not args.skip_rusltc, not args.skip_taiga)
    print("\nOpen corpus collection finished")
    for key, value in stats.items():
        print(f"{key}: {value}")
    print(f"Output: {args.output.resolve()}")
    print("Review each source license and attribution before redistribution or model release.")


if __name__ == "__main__":
    main()
