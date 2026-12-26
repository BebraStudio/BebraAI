"""Collect Russian works and their Wikisource subpages for pretraining.

The collector follows only same-work subpages (Parent title/Chapter), not every
outgoing link, to avoid accidentally crawling unrelated references.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from html.parser import HTMLParser
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

API_URL = "https://ru.wikisource.org/w/api.php"
DEFAULT_QUERIES = [
    "научно-популярная литература", "учебник физика", "учебник математика",
    "биология", "география", "астрономия", "история науки",
    "техника", "лингвистика", "естествознание",
]
USER_AGENT = "BebraAI-CorpusBuilder/0.2 (local educational project)"
LICENSE_NOTE = (
    "Check the individual Wikisource page's rights notice. Preserve attribution "
    "and comply with the applicable license, including share-alike terms."
)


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


def is_toc_like(text: str) -> bool:
    """Reject obvious contents pages that are mostly short heading-like lines."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < 5:
        return False
    short_lines = sum(len(line) <= 100 for line in lines)
    sentence_lines = sum(bool(re.search(r"[.!?…][»”)]?$", line)) for line in lines)
    return short_lines / len(lines) >= 0.85 and sentence_lines / len(lines) < 0.15



def page_rejection_reason(text: str, min_chars: int) -> str | None:
    """Return a diagnostic reason when a candidate page is not usable."""
    if not text:
        return "empty"
    if len(text) < min_chars:
        return "too_short"
    if not is_russian_text(text):
        return "not_russian"
    if is_toc_like(text):
        return "table_of_contents"
    return None


def select_new_root_pages(
    root_pages: list[dict[str, Any]],
    existing_manifest: dict[str, dict[str, Any]],
    limit: int,
) -> list[dict[str, Any]]:
    """Select only new root texts, leaving most of the budget for chapters."""
    return [
        page for page in root_pages
        if str(page.get("pageid", "")) not in existing_manifest
    ][:limit]


def is_child_page(parent_title: str, child_title: str) -> bool:
    """Only follow subpages belonging to the selected work."""
    parent = parent_title.replace("_", " ").rstrip("/")
    child = child_title.replace("_", " ")
    return child.startswith(parent + "/")


def is_retryable_api_error(payload: dict[str, Any]) -> bool:
    error = payload.get("error", {})
    return isinstance(error, dict) and error.get("code") in {
        "cirrussearch-too-busy-error", "maxlag", "ratelimited",
    }


def api_request(
    params: dict[str, Any], timeout: int = 25, retries: int = 3,
    backoff_seconds: float = 1.0, max_wait_seconds: float = 8.0,
) -> dict[str, Any]:
    """Call MediaWiki politely, retrying temporary overload and network failures."""
    query = urllib.parse.urlencode({**params, "format": "json", "formatversion": 2})
    # POST keeps large lists of page titles out of the URL (HTTP 414).
    request = urllib.request.Request(
        API_URL,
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
        retry_after = 0.0
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if "error" not in payload:
                return payload
            if not is_retryable_api_error(payload):
                raise RuntimeError(f"Wikisource API error: {payload['error']}")
            last_error = RuntimeError(f"Wikisource API temporarily busy: {payload['error']}")
        except urllib.error.HTTPError as exc:
            if exc.code not in {429, 500, 502, 503, 504}:
                raise
            try:
                retry_after = float(exc.headers.get("Retry-After", "0"))
            except (TypeError, ValueError):
                retry_after = 0.0
            last_error = exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last_error = exc

        if attempt + 1 < retries:
            # A server may send an unusually long Retry-After value. Keep the
            # collector responsive; repeated failures will be skipped per page.
            wait = min(max(retry_after, backoff_seconds * (2 ** attempt)), max_wait_seconds)
            print(f"Temporary Wikisource/API failure; retry {attempt + 1}/{retries - 1} in {wait:.1f}s")
            time.sleep(wait)

    raise RuntimeError(
        f"Wikisource request failed after {retries} attempts: {last_error}"
    ) from last_error


def search_page_ids(query: str, limit: int, delay: float) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    offset = 0
    while len(results) < limit:
        batch_size = min(50, limit - len(results))
        payload = api_request({
            "action": "query", "list": "search", "srsearch": query,
            "srnamespace": 0, "srlimit": batch_size, "sroffset": offset,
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


class _PageTextParser(HTMLParser):
    """Extract readable text from MediaWiki's rendered page HTML."""

    BLOCK_TAGS = {
        "p", "br", "div", "section", "h1", "h2", "h3", "h4", "h5",
        "li", "tr", "blockquote",
    }
    SKIP_TAGS = {"script", "style", "noscript"}
    SKIP_CLASSES = {
        "mw-editsection", "reference", "mw-references-wrap", "navbox",
        "catlinks", "printfooter", "metadata", "toc",
    }
    VOID_TAGS = {"area", "base", "br", "col", "embed", "hr", "img",
                 "input", "link", "meta", "param", "source", "track", "wbr"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.stack: list[tuple[str, bool]] = []
        self.content_depth: int | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attrs_dict = dict(attrs)
        classes = set((attrs_dict.get("class") or "").split())
        parent_skipping = any(skipping for _, skipping in self.stack)
        skipping = parent_skipping or tag in self.SKIP_TAGS or bool(classes & self.SKIP_CLASSES)
        if tag not in self.VOID_TAGS:
            self.stack.append((tag, skipping))
        if "mw-parser-output" in classes and self.content_depth is None:
            self.content_depth = len(self.stack)
        if self.content_depth is not None and len(self.stack) >= self.content_depth and not skipping:
            if tag in self.BLOCK_TAGS:
                self.parts.append("\\n")

    def handle_endtag(self, tag: str) -> None:
        if self.content_depth is not None and self.stack:
            if len(self.stack) >= self.content_depth:
                if not any(skipping for _, skipping in self.stack):
                    self.parts.append("\\n")
        for index in range(len(self.stack) - 1, -1, -1):
            if self.stack[index][0] == tag:
                del self.stack[index:]
                break
        if self.content_depth is not None and len(self.stack) < self.content_depth:
            self.content_depth = None

    def handle_data(self, data: str) -> None:
        if self.content_depth is None:
            return
        if any(skipping for _, skipping in self.stack):
            return
        value = data.strip()
        if value:
            self.parts.append(value + " ")


def html_to_text(html: str) -> str:
    """Convert rendered MediaWiki HTML into clean plain text."""
    parser = _PageTextParser()
    parser.feed(html)
    parser.close()
    return normalize_text("".join(parser.parts))


def fetch_rendered_page_text(page_id: int) -> str:
    """Fetch a fully rendered page; Wikisource TextExtracts may return empty extracts."""
    payload = api_request({
        "action": "parse",
        "pageid": page_id,
        "prop": "text",
        "disableeditsection": 1,
        "disabletoc": 1,
    })
    parsed = payload.get("parse", {})
    rendered = parsed.get("text", "")
    if isinstance(rendered, dict):
        rendered = rendered.get("*", "")
    return html_to_text(str(rendered))


def fetch_page_text_or_skip(
    page: dict[str, Any], failures: list[dict[str, Any]],
) -> str:
    """Fetch one page without allowing a temporary source failure to abort the run."""
    page_id = int(page.get("pageid", 0))
    try:
        return fetch_rendered_page_text(page_id)
    except RuntimeError as exc:
        failure = {
            "pageid": page_id,
            "title": str(page.get("title", "")),
            "error": str(exc),
        }
        failures.append(failure)
        print(f"Warning: skipping page {page_id} ({failure['title']}): {exc}")
        return ""


def fetch_page_details(page_ids: list[int], delay: float) -> list[dict[str, Any]]:
    pages: list[dict[str, Any]] = []
    for start in range(0, len(page_ids), 20):
        batch = page_ids[start:start + 20]
        payload = api_request({
            "action": "query",
            "pageids": "|".join(str(page_id) for page_id in batch),
            "prop": "info|links",
            "inprop": "url",
            "plnamespace": 0,
            "pllimit": "max",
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
    max_root_pages: int = 25,
) -> dict[str, Any]:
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

    roots: dict[int, dict[str, Any]] = {}
    search_failures = 0
    for query in queries:
        print(f"Search: {query}")
        try:
            search_results = search_page_ids(query, limit_per_query, delay)
        except RuntimeError as exc:
            search_failures += 1
            print(f"Warning: skipping search query after retries: {exc}")
            continue
        for item in search_results:
            if item.get("ns") == 0:
                roots[int(item["pageid"])] = item
            if len(roots) >= max_pages * 2:
                break
        if len(roots) >= max_pages * 2:
            break

    # Fetch metadata for all search candidates to discover their chapters, but
    # reserve only part of the content-download budget for root pages.
    root_ids = list(roots)
    root_metadata = fetch_page_details(root_ids, delay) if root_ids else []
    selected_root_pages = select_new_root_pages(
        root_metadata, manifest, max_root_pages
    )
    text_fetch_failures: list[dict[str, Any]] = []
    for page in selected_root_pages:
        page["extract"] = fetch_page_text_or_skip(page, text_fetch_failures)

    # Follow only child pages under a work's title, such as Book/Chapter.
    child_title_to_parent: dict[str, str] = {}
    root_titles = {str(page.get("title", "")) for page in root_metadata}
    for page in root_metadata:
        parent_title = str(page.get("title", ""))
        for link in page.get("links", []):
            child_title = str(link.get("title", ""))
            if child_title in root_titles or not is_child_page(parent_title, child_title):
                continue
            child_title_to_parent[child_title] = parent_title

    # prop=links returns titles but not page IDs, so resolve titles explicitly.
    child_ids_by_title: dict[str, int] = {}
    child_titles = list(child_title_to_parent)
    for start in range(0, len(child_titles), 50):
        batch = child_titles[start:start + 50]
        payload = api_request({
            "action": "query", "titles": "|".join(batch), "prop": "info",
        })
        for item in payload.get("query", {}).get("pages", []):
            if "pageid" in item:
                child_ids_by_title[str(item.get("title", ""))] = int(item["pageid"])
        if start + 50 < len(child_titles):
            time.sleep(delay)

    child_to_parent = {
        page_id: child_title_to_parent[title]
        for title, page_id in child_ids_by_title.items()
        if str(page_id) not in manifest
    }
    remaining = max(0, max_pages - len(selected_root_pages))
    child_ids = list(child_to_parent)[:remaining]
    child_pages = fetch_page_details(child_ids, delay) if child_ids else []
    for page in child_pages:
        page["extract"] = fetch_page_text_or_skip(page, text_fetch_failures)
    pages = [(page, None) for page in selected_root_pages]
    pages.extend((page, child_to_parent.get(int(page.get("pageid", 0)))) for page in child_pages)

    known_hashes: set[str] = set()
    for path in output.glob("*.txt"):
        try:
            known_hashes.add(text_hash(path.read_text(encoding="utf-8")))
        except (OSError, UnicodeError):
            continue

    added = duplicates = rejected = toc_rejected = 0
    rejection_counts = {"empty": 0, "too_short": 0, "not_russian": 0, "table_of_contents": 0}
    rejection_examples: list[dict[str, Any]] = []
    observed_lengths: list[int] = []
    for page, parent_title in pages:
        page_id = int(page.get("pageid", 0))
        title = str(page.get("title", "")).strip()
        text = normalize_text(str(page.get("extract", "")))
        observed_lengths.append(len(text))
        reason = page_rejection_reason(text, min_chars)
        if reason:
            rejected += 1
            rejection_counts[reason] += 1
            if len(rejection_examples) < 12:
                rejection_examples.append({
                    "title": title,
                    "reason": reason,
                    "characters": len(text),
                    "preview": text[:160],
                })
            if reason == "table_of_contents":
                toc_rejected += 1
            continue
        digest = text_hash(text)
        if digest in known_hashes:
            duplicates += 1
            continue
        known_hashes.add(digest)
        filename = f"wikisource_{page_id}.txt"
        (output / filename).write_text(text + "\n", encoding="utf-8")
        url = page.get("fullurl") or (
            "https://ru.wikisource.org/wiki/"
            + urllib.parse.quote(title.replace(" ", "_"), safe="()/")
        )
        manifest[str(page_id)] = {
            "pageid": page_id,
            "title": title,
            "url": url,
            "file": filename,
            "sha256": digest,
            "characters": len(text),
            "source": "Russian Wikisource",
            "parent_work": parent_title,
            "license_note": LICENSE_NOTE,
            "license_review_required": True,
        }
        added += 1

    manifest_path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n"
                for _, item in sorted(manifest.items(), key=lambda pair: int(pair[0]))),
        encoding="utf-8",
    )
    return {
        "root_search_results": len(roots),
        "search_failures": search_failures,
        "root_candidates_inspected": len(root_metadata),
        "root_pages_fetched": len(selected_root_pages),
        "child_pages_found": len(child_to_parent),
        "child_pages_fetched": len(child_pages),
        "text_fetch_failures": len(text_fetch_failures),
        "text_fetch_failure_examples": text_fetch_failures[:10],
        "page_budget": max_pages,
        "root_page_budget": max_root_pages,
        "downloaded": added,
        "duplicates": duplicates,
        "rejected": rejected,
        "rejection_counts": rejection_counts,
        "rejection_examples": rejection_examples,
        "observed_text_chars": {
            "min": min(observed_lengths, default=0),
            "max": max(observed_lengths, default=0),
            "average": round(sum(observed_lengths) / len(observed_lengths), 1) if observed_lengths else 0,
        },
        "toc_rejected": toc_rejected,
        "manifest_entries": len(manifest),
        "total_characters_on_disk": sum(
            item["characters"] for item in manifest.values()
            if item.get("file") and (output / item["file"]).exists()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect Russian works and their subpages from Wikisource"
    )
    parser.add_argument("--output", type=Path, default=Path("data/pretrain/collected"))
    parser.add_argument("--query", action="append", dest="queries",
                        help="Search topic; can be repeated")
    parser.add_argument("--limit-per-query", type=int, default=30)
    parser.add_argument("--max-pages", type=int, default=200,
                        help="Maximum page texts to fetch in this run")
    parser.add_argument("--max-root-pages", type=int, default=25,
                        help="Maximum root-page texts; remaining budget is used for chapters")
    parser.add_argument("--min-chars", type=int, default=1200)
    parser.add_argument("--delay", type=float, default=0.5)
    args = parser.parse_args()
    if min(args.limit_per_query, args.max_pages, args.max_root_pages, args.min_chars) < 1:
        parser.error("limits and min-chars must be positive")
    if args.delay < 0.2:
        parser.error("--delay must be at least 0.2 seconds")

    stats = collect(
        output=args.output, queries=args.queries or DEFAULT_QUERIES,
        limit_per_query=args.limit_per_query, max_pages=args.max_pages,
        min_chars=args.min_chars, delay=args.delay,
        max_root_pages=args.max_root_pages,
    )
    print("\nCorpus collection finished")
    for key, value in stats.items():
        print(f"{key}: {value}")
    print(f"Output: {args.output.resolve()}")
    print(f"Manifest: {(args.output / 'manifest.jsonl').resolve()}")
    print("Review each source page's rights notice before redistribution or model release.")


if __name__ == "__main__":
    main()
