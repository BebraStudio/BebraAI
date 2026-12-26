"""Collect Russian texts from Wikisource for a locally auditable pretraining corpus.

The collector preserves source URLs and license-review notes. It does not claim
that every individual work is public domain: review each page's rights notice
before redistributing a corpus or model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

API_URL = "https://ru.wikisource.org/w/api.php"
DEFAULT_QUERIES = [
    "наука", "история", "география", "математика", "физика",
    "биология", "астрономия", "техника", "философия", "экономика",
    "языкознание", "образование",
]
USER_AGENT = "BebraAI-CorpusBuilder/0.1 (local educational project)"
LICENSE_NOTE = (
    "Wikisource content is generally public domain or available under free "
    "licenses such as CC BY-SA; verify the individual page's rights notice. "
    "Preserve attribution and comply with the applicable license."
)


def normalize_text(text: str) -> str:
    text = text.replace("\\r\\n", "\\n").replace("\\r", "\\n")
    text = re.sub(r"[ \\t]+", " ", text)
    text = re.sub(r"\\n{3,}", "\\n\\n", text)
    return text.strip()


def is_russian_text(text: str, minimum_ratio: float = 0.25) -> bool:
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return False
    cyrillic = sum("А" <= char <= "я" or char in "Ёё" for char in letters)
    return cyrillic / len(letters) >= minimum_ratio


def text_hash(text: str) -> str:
    normalized = re.sub(r"\\s+", " ", text).casefold().strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def api_request(params: dict[str, Any], timeout: int = 30) -> dict[str, Any]:
    query = urllib.parse.urlencode({**params, "format": "json", "formatversion": 2})
    request = urllib.request.Request(
        f"{API_URL}?{query}",
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if "error" in payload:
        raise RuntimeError(f"Wikisource API error: {payload['error']}")
    return payload


def search_page_ids(query: str, limit: int, delay: float) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    offset = 0
    while len(results) < limit:
        batch_size = min(50, limit - len(results))
        payload = api_request({
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srnamespace": 0,
            "srlimit": batch_size,
            "sroffset": offset,
        })
        batch = payload.get("query", {}).get("search", [])
        if not batch:
            break
        results.extend(batch)
        offset += len(batch)
        if len(batch) < batch_size:
            break
        time.sleep(delay)
    return results


def fetch_page_texts(page_ids: list[int], delay: float) -> list[dict[str, Any]]:
    pages: list[dict[str, Any]] = []
    for start in range(0, len(page_ids), 20):
        batch = page_ids[start:start + 20]
        payload = api_request({
            "action": "query",
            "pageids": "|".join(str(page_id) for page_id in batch),
            "prop": "extracts|info",
            "explaintext": 1,
            "exsectionformat": "plain",
            "inprop": "url",
        })
        pages.extend(payload.get("query", {}).get("pages", []))
        if start + 20 < len(page_ids):
            time.sleep(delay)
    return pages


def collect(
    output: Path,
    queries: list[str],
    limit_per_query: int = 30,
    max_pages: int = 200,
    min_chars: int = 1200,
    delay: float = 0.5,
) -> dict[str, int]:
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.jsonl"
    manifest: dict[str, dict[str, Any]] = {}
    if manifest_path.exists():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
                manifest[str(item["pageid"])] = item
            except (json.JSONDecodeError, KeyError, TypeError):
                continue

    candidates: dict[int, dict[str, Any]] = {}
    for query in queries:
        print(f"Search: {query}")
        for item in search_page_ids(query, limit_per_query, delay):
            if item.get("ns") == 0:
                candidates[int(item["pageid"])] = item
            if len(candidates) >= max_pages:
                break
        if len(candidates) >= max_pages:
            break

    page_ids = [page_id for page_id in candidates if str(page_id) not in manifest]
    pages = fetch_page_texts(page_ids, delay) if page_ids else []
    known_hashes: set[str] = set()
    for path in output.glob("*.txt"):
        try:
            known_hashes.add(text_hash(path.read_text(encoding="utf-8")))
        except (OSError, UnicodeError):
            continue

    added = duplicates = rejected = 0
    for page in pages:
        page_id = int(page.get("pageid", 0))
        title = str(page.get("title", "")).strip()
        text = normalize_text(str(page.get("extract", "")))
        if len(text) < min_chars or not is_russian_text(text):
            rejected += 1
            continue
        digest = text_hash(text)
        if digest in known_hashes:
            duplicates += 1
            continue
        known_hashes.add(digest)
        filename = f"wikisource_{page_id}.txt"
        (output / filename).write_text(text + "\\n", encoding="utf-8")
        url = page.get("fullurl") or (
            "https://ru.wikisource.org/wiki/"
            + urllib.parse.quote(title.replace(" ", "_"), safe="()")
        )
        manifest[str(page_id)] = {
            "pageid": page_id,
            "title": title,
            "url": url,
            "file": filename,
            "sha256": digest,
            "characters": len(text),
            "source": "Russian Wikisource",
            "license_note": LICENSE_NOTE,
            "license_review_required": True,
        }
        added += 1

    manifest_path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\\n"
                for _, item in sorted(manifest.items(), key=lambda pair: int(pair[0]))),
        encoding="utf-8",
    )
    return {
        "search_results": len(candidates),
        "downloaded": added,
        "duplicates": duplicates,
        "rejected": rejected,
        "manifest_entries": len(manifest),
        "characters_added": sum(
            item["characters"] for item in manifest.values()
            if item.get("file") and (output / item["file"]).exists()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect Russian free-content texts from Wikisource"
    )
    parser.add_argument("--output", type=Path, default=Path("data/pretrain/collected"))
    parser.add_argument("--query", action="append", dest="queries",
                        help="Search topic; can be repeated")
    parser.add_argument("--limit-per-query", type=int, default=30)
    parser.add_argument("--max-pages", type=int, default=200)
    parser.add_argument("--min-chars", type=int, default=1200)
    parser.add_argument("--delay", type=float, default=0.5)
    args = parser.parse_args()
    if min(args.limit_per_query, args.max_pages, args.min_chars) < 1:
        parser.error("limits and min-chars must be positive")
    if args.delay < 0.2:
        parser.error("--delay must be at least 0.2 seconds to avoid aggressive requests")

    stats = collect(
        output=args.output,
        queries=args.queries or DEFAULT_QUERIES,
        limit_per_query=args.limit_per_query,
        max_pages=args.max_pages,
        min_chars=args.min_chars,
        delay=args.delay,
    )
    print("\\nCorpus collection finished")
    for key, value in stats.items():
        print(f"{key}: {value}")
    print(f"Output: {args.output.resolve()}")
    print(f"Manifest: {(args.output / 'manifest.jsonl').resolve()}")
    print("Review each source page's rights notice before redistribution or model release.")


if __name__ == "__main__":
    main()
