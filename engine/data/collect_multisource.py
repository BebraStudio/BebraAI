"""Collect Russian educational articles from independent Wikimedia sources.

This adapter uses plain-text MediaWiki extracts from Wikipedia and Wikibooks.
It writes a separate manifest so it can coexist with the existing Wikisource
collector without changing or deleting its data.
"""
from __future__ import annotations

import argparse
import email.utils
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

SOURCES = {
    "wikipedia": {
        "name": "Russian Wikipedia",
        "api": "https://ru.wikipedia.org/w/api.php",
        "queries": ["научно-популярная статья", "физика", "биология", "география",
                    "астрономия", "математика", "технологии", "история науки"],
        "license_note": "Review the article footer and current Wikimedia terms. "
                        "Wikipedia text is generally available under CC BY-SA; "
                        "preserve attribution and share-alike obligations.",
    },
    "wikibooks": {
        "name": "Russian Wikibooks",
        "api": "https://ru.wikibooks.org/w/api.php",
        "queries": ["учебник физика", "учебник математика", "биология",
                    "программирование", "естественные науки"],
        "license_note": "Review the individual book's rights notice. Wikibooks "
                        "content is commonly CC BY-SA; preserve attribution and "
                        "share-alike obligations.",
    },
    "wikiversity": {
        "name": "Russian Wikiversity",
        "api": "https://ru.wikiversity.org/w/api.php",
        "queries": ["учебный курс", "лекция", "лабораторная работа",
                    "математический анализ", "информатика", "биология"],
        "license_note": "Review the individual page and revision rights notice. "
                        "Wikiversity content is commonly CC BY-SA; preserve "
                        "attribution and share-alike obligations.",
    },
}
USER_AGENT = "BebraAI-MultiSourceCorpus/0.1 (educational research project)"
REQUEST_INTERVAL_SECONDS = 3.0
MAX_RETRY_WAIT_SECONDS = 120.0
_LAST_REQUEST_AT = 0.0


def _retry_wait_seconds(error: Exception, attempt: int) -> float:
    """Return a conservative delay, honoring a server-provided Retry-After."""
    fallback = min(15.0 * (2 ** attempt), MAX_RETRY_WAIT_SECONDS)
    if isinstance(error, urllib.error.HTTPError):
        retry_after = error.headers.get("Retry-After") if error.headers else None
        if retry_after:
            try:
                return min(max(float(retry_after), fallback), MAX_RETRY_WAIT_SECONDS)
            except ValueError:
                try:
                    retry_at = email.utils.parsedate_to_datetime(retry_after)
                    now = email.utils.parsedate_to_datetime(email.utils.formatdate(usegmt=True))
                    seconds = (retry_at - now).total_seconds()
                    return min(max(seconds, fallback), MAX_RETRY_WAIT_SECONDS)
                except (TypeError, ValueError, OverflowError):
                    pass
    return fallback



def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def is_russian_text(text: str, minimum_ratio: float = 0.25) -> bool:
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return False
    cyrillic = sum("А" <= char <= "я" or char in "Ёё" for char in letters)
    return cyrillic / len(letters) >= minimum_ratio


def text_hash(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text).casefold().strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def api_request(
    api_url: str,
    params: dict[str, Any],
    timeout: int = 15,
    retries: int = 2,
) -> dict[str, Any]:
    query = urllib.parse.urlencode({**params, "format": "json", "formatversion": 2})
    request = urllib.request.Request(
        api_url,
        data=query.encode("utf-8"),
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
            "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
        },
        method="POST",
    )
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            global _LAST_REQUEST_AT
            now = time.monotonic()
            wait_for_slot = REQUEST_INTERVAL_SECONDS - (now - _LAST_REQUEST_AT)
            if _LAST_REQUEST_AT and wait_for_slot > 0:
                time.sleep(wait_for_slot)
            _LAST_REQUEST_AT = time.monotonic()
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if "error" in payload:
                error = payload["error"]
                if not isinstance(error, dict) or error.get("code") not in {
                    "maxlag", "ratelimited", "readonly", "cirrussearch-too-busy-error"
                }:
                    raise RuntimeError(f"MediaWiki API error: {error}")
                last_error = RuntimeError(f"Temporary MediaWiki error: {error}")
            else:
                return payload
        except urllib.error.HTTPError as exc:
            if exc.code not in {429, 500, 502, 503, 504}:
                raise
            last_error = exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last_error = exc
        if attempt + 1 < retries:
            wait = _retry_wait_seconds(last_error, attempt)
            print(f"  temporary error; retry {attempt + 1}/{retries - 1} in {wait:.0f}s")
            time.sleep(wait)
    raise RuntimeError(f"MediaWiki request failed after {retries} attempts: {last_error}") from last_error


def search_pages(api_url: str, query: str, limit: int, timeout: int, retries: int) -> list[dict[str, Any]]:
    payload = api_request(api_url, {
        "action": "query", "list": "search", "srsearch": query,
        "srnamespace": 0, "srlimit": min(50, limit),
    }, timeout, retries)
    return payload.get("query", {}).get("search", [])


def fetch_pages(
    api_url: str, page_ids: list[int], timeout: int, retries: int,
) -> list[dict[str, Any]]:
    if not page_ids:
        return []
    payload = api_request(api_url, {
        "action": "query",
        "pageids": "|".join(str(page_id) for page_id in page_ids),
        "prop": "extracts|info",
        "inprop": "url",
        "explaintext": 1,
        "exsectionformat": "plain",
        "exchars": 100000,
    }, timeout, retries)
    return payload.get("query", {}).get("pages", [])


def collect(
    output: Path,
    max_pages: int = 50,
    limit_per_query: int = 8,
    min_chars: int = 1200,
    timeout: int = 15,
    retries: int = 2,
) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest_multisource.jsonl"
    manifest: dict[str, dict[str, Any]] = {}
    if manifest_path.exists():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
                manifest[str(item["key"])] = item
            except (json.JSONDecodeError, KeyError, TypeError):
                continue

    known_hashes: set[str] = set()
    for path in output.glob("*.txt"):
        try:
            known_hashes.add(text_hash(path.read_text(encoding="utf-8")))
        except (OSError, UnicodeError):
            pass

    stats: dict[str, Any] = {
        "downloaded": 0,
        "duplicates": 0,
        "rejected": 0,
        "rejection_reasons": {"empty": 0, "too_short": 0, "non_russian": 0},
        "accepted_characters": 0,
        "source_stats": {},
        "request_failures": 0,
    }
    source_items = list(SOURCES.items())
    for source_index, (source_id, source) in enumerate(source_items):
        remaining_total = max_pages - stats["downloaded"]
        if remaining_total <= 0:
            break
        remaining_sources = len(source_items) - source_index
        source_budget = (remaining_total + remaining_sources - 1) // remaining_sources
        print(f"\nSource: {source['name']} (budget: {source_budget} pages)")
        candidates: dict[int, dict[str, Any]] = {}
        query_failures = 0
        consecutive_query_failures = 0
        for query in source["queries"]:
            if len(candidates) >= max_pages * 2:
                break
            print(f"  Search: {query}")
            try:
                for item in search_pages(source["api"], query, limit_per_query, timeout, retries):
                    if item.get("ns") == 0:
                        candidates[int(item["pageid"])] = item
                consecutive_query_failures = 0
            except RuntimeError as exc:
                query_failures += 1
                consecutive_query_failures += 1
                stats["request_failures"] += 1
                print(f"  Warning: skipped query: {exc}")
                if consecutive_query_failures >= 2:
                    print("  Source appears unavailable; moving to the next source.")
                    break

        source_added = source_duplicates = source_rejected = 0
        source_rejection_reasons = {"empty": 0, "too_short": 0, "non_russian": 0}
        source_accepted_characters = 0
        # The budget counts accepted documents, not candidate IDs: many search
        # results are short or unsuitable, so keep trying later candidates.
        ids = [page_id for page_id in candidates if f"{source_id}:{page_id}" not in manifest]
        for start in range(0, len(ids), 20):
            if source_added >= source_budget or stats["downloaded"] >= max_pages:
                break
            batch = ids[start:start + 20]
            try:
                pages = fetch_pages(source["api"], batch, timeout, retries)
            except RuntimeError as exc:
                stats["request_failures"] += 1
                print(f"  Warning: skipped batch of {len(batch)} pages: {exc}")
                continue
            for page in pages:
                page_id = int(page.get("pageid", 0))
                title = str(page.get("title", "")).strip()
                body = normalize_text(str(page.get("extract", "")))
                rejection_reason = None
                if not body:
                    rejection_reason = "empty"
                elif len(body) < min_chars:
                    rejection_reason = "too_short"
                elif not is_russian_text(body):
                    rejection_reason = "non_russian"
                if rejection_reason:
                    source_rejected += 1
                    source_rejection_reasons[rejection_reason] += 1
                    stats["rejected"] += 1
                    stats["rejection_reasons"][rejection_reason] += 1
                    continue
                digest = text_hash(body)
                if digest in known_hashes:
                    source_duplicates += 1
                    continue
                known_hashes.add(digest)
                key = f"{source_id}:{page_id}"
                filename = f"{source_id}_{page_id}.txt"
                (output / filename).write_text(body + "\n", encoding="utf-8")
                url = page.get("fullurl") or (
                    "https://" + source["api"].split("/")[2] + "/wiki/"
                    + urllib.parse.quote(title.replace(" ", "_"), safe="()")
                )
                manifest[key] = {
                    "key": key, "pageid": page_id, "title": title, "url": url,
                    "file": filename, "sha256": digest, "characters": len(body),
                    "source": source["name"], "license_note": source["license_note"],
                    "license_review_required": True,
                }
                source_added += 1
                source_accepted_characters += len(body)
                stats["downloaded"] += 1
                stats["accepted_characters"] += len(body)
                if source_added >= source_budget or stats["downloaded"] >= max_pages:
                    break
            if source_added >= source_budget or stats["downloaded"] >= max_pages:
                break
        stats["duplicates"] += source_duplicates
        stats["source_stats"][source_id] = {
            "candidates": len(candidates),
            "downloaded": source_added,
            "accepted_characters": source_accepted_characters,
            "duplicates": source_duplicates,
            "rejected": source_rejected,
            "rejection_reasons": source_rejection_reasons,
            "query_failures": query_failures,
        }

    manifest_path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n"
                for _, item in sorted(manifest.items())),
        encoding="utf-8",
    )
    stats["manifest_entries"] = len(manifest)
    stats["total_characters_on_disk"] = sum(
        item["characters"] for item in manifest.values()
        if item.get("file") and (output / item["file"]).exists()
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Russian text from Wikipedia and Wikibooks")
    parser.add_argument("--output", type=Path, default=Path("data/pretrain/collected"))
    parser.add_argument("--max-pages", type=int, default=50)
    parser.add_argument("--limit-per-query", type=int, default=8)
    parser.add_argument("--min-chars", type=int, default=1200)
    parser.add_argument("--timeout", type=int, default=15)
    parser.add_argument("--retries", type=int, default=2)
    args = parser.parse_args()
    if min(args.max_pages, args.limit_per_query, args.min_chars, args.timeout, args.retries) < 1:
        parser.error("all numeric limits must be positive")
    stats = collect(args.output, args.max_pages, args.limit_per_query,
                    args.min_chars, args.timeout, args.retries)
    print("\nMulti-source collection finished")
    for key, value in stats.items():
        print(f"{key}: {value}")
    print(f"Output: {args.output.resolve()}")
    print("Review source licenses and attribution before redistribution or model release.")


if __name__ == "__main__":
    main()
