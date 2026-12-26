from pathlib import Path

from engine.data import collect_multisource


def test_normalize_text_and_hash():
    assert collect_multisource.normalize_text("  Привет\r\n\r\nмир ") == "Привет\n\nмир"
    assert collect_multisource.text_hash("Привет  мир") == collect_multisource.text_hash("ПРИВЕТ\nМИР")


def test_russian_filter():
    assert collect_multisource.is_russian_text("Это русский текст о науке.")
    assert not collect_multisource.is_russian_text("This is an English article.")


def test_fetch_pages_uses_plaintext_extracts(monkeypatch):
    captured = {}

    def fake_request(api_url, params, timeout, retries):
        captured.update(params)
        return {"query": {"pages": [{"pageid": 7, "title": "Тест", "extract": "Текст"}]}}

    monkeypatch.setattr(collect_multisource, "api_request", fake_request)
    pages = collect_multisource.fetch_pages("https://example.test/api.php", [7], 10, 2)
    assert pages[0]["extract"] == "Текст"
    assert captured["prop"] == "extracts|info"
    assert captured["explaintext"] == 1
    assert captured["pageids"] == "7"


def test_api_request_retries_network_error(monkeypatch):
    calls = {"count": 0}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"query": {}}'

    def fake_urlopen(request, timeout):
        calls["count"] += 1
        if calls["count"] == 1:
            raise collect_multisource.urllib.error.URLError("temporary reset")
        return Response()

    monkeypatch.setattr(collect_multisource.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(collect_multisource.time, "sleep", lambda _: None)
    assert collect_multisource.api_request("https://example.test/api.php", {"action": "query"}) == {"query": {}}
    assert calls["count"] == 2


def test_source_manifest_namespaces_ids():
    assert "wikipedia" in collect_multisource.SOURCES
    assert "wikibooks" in collect_multisource.SOURCES
    assert "wikiversity" in collect_multisource.SOURCES
    assert len({source["api"] for source in collect_multisource.SOURCES.values()}) == 3


def test_retry_wait_uses_retry_after_and_conservative_fallback():
    from email.message import Message

    headers = Message()
    headers["Retry-After"] = "45"
    error = collect_multisource.urllib.error.HTTPError(
        "https://example.test/api.php", 429, "rate limited", headers, None
    )
    assert collect_multisource._retry_wait_seconds(error, 0) == 45.0
    assert collect_multisource._retry_wait_seconds(RuntimeError("temporary"), 0) == 15.0


def test_collector_keeps_trying_candidates_after_rejected_pages(tmp_path, monkeypatch):
    monkeypatch.setattr(collect_multisource, "SOURCES", {
        "test": {
            "name": "Test source",
            "api": "https://example.test/api.php",
            "queries": ["test"],
            "license_note": "test license",
        }
    })
    monkeypatch.setattr(
        collect_multisource, "search_pages",
        lambda *args: [{"pageid": page_id, "ns": 0} for page_id in range(1, 5)],
    )

    def fake_fetch_pages(api_url, page_ids, timeout, retries):
        return [
            {
                "pageid": page_id,
                "title": f"Page {page_id}",
                "extract": ("Коротко" if page_id < 3 else (f"Страница {page_id}. " + "Это достаточно длинный русский текст. " * 50)),
                "fullurl": f"https://example.test/wiki/{page_id}",
            }
            for page_id in page_ids
        ]

    monkeypatch.setattr(collect_multisource, "fetch_pages", fake_fetch_pages)
    stats = collect_multisource.collect(
        tmp_path, max_pages=2, limit_per_query=4, min_chars=100,
        timeout=1, retries=1,
    )
    assert stats["downloaded"] == 2
    assert stats["rejected"] == 2
    assert (tmp_path / "test_3.txt").exists()
    assert (tmp_path / "test_4.txt").exists()


def test_collector_reports_rejection_reasons_and_accepted_characters(tmp_path, monkeypatch):
    monkeypatch.setattr(collect_multisource, "SOURCES", {
        "test": {
            "name": "Test source",
            "api": "https://example.test/api.php",
            "queries": ["test"],
            "license_note": "test license",
        }
    })
    monkeypatch.setattr(
        collect_multisource, "search_pages",
        lambda *args: [{"pageid": page_id, "ns": 0} for page_id in range(1, 5)],
    )

    extracts = {
        1: "",
        2: "Короткий текст",
        3: "This is a sufficiently long English-only article. " * 10,
        4: "Это достаточно длинный русский учебный текст. " * 10,
    }

    def fake_fetch_pages(api_url, page_ids, timeout, retries):
        return [
            {
                "pageid": page_id,
                "title": f"Page {page_id}",
                "extract": extracts[page_id],
                "fullurl": f"https://example.test/wiki/{page_id}",
            }
            for page_id in page_ids
        ]

    monkeypatch.setattr(collect_multisource, "fetch_pages", fake_fetch_pages)
    stats = collect_multisource.collect(
        tmp_path, max_pages=1, limit_per_query=4, min_chars=100,
        timeout=1, retries=1,
    )

    assert stats["downloaded"] == 1
    assert stats["rejected"] == 3
    assert stats["rejection_reasons"] == {
        "empty": 1, "too_short": 1, "non_russian": 1,
    }
    normalized_length = len(collect_multisource.normalize_text(extracts[4]))
    assert stats["accepted_characters"] == normalized_length
    source_stats = stats["source_stats"]["test"]
    assert source_stats["accepted_characters"] == normalized_length
    assert source_stats["rejection_reasons"] == stats["rejection_reasons"]
