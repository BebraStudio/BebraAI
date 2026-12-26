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
    assert collect_multisource.SOURCES["wikipedia"]["api"] != collect_multisource.SOURCES["wikibooks"]["api"]


def test_retry_wait_uses_retry_after_and_conservative_fallback():
    from email.message import Message

    headers = Message()
    headers["Retry-After"] = "45"
    error = collect_multisource.urllib.error.HTTPError(
        "https://example.test/api.php", 429, "rate limited", headers, None
    )
    assert collect_multisource._retry_wait_seconds(error, 0) == 45.0
    assert collect_multisource._retry_wait_seconds(RuntimeError("temporary"), 0) == 15.0
