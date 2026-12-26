from engine.data import collect_corpus
from engine.data.collect_corpus import (
    api_request,
    fetch_page_text_or_skip,
    is_child_page,
    is_retryable_api_error,
    is_russian_text,
    is_toc_like,
    html_to_text,
    normalize_text,
    page_rejection_reason,
    select_new_root_pages,
    text_hash,
)


def test_normalize_text_collapses_whitespace():
    assert normalize_text("  Привет\r\n\r\n\nмир  ") == "Привет\n\nмир"


def test_russian_text_filter_accepts_cyrillic_and_rejects_english():
    assert is_russian_text("Это достаточно длинный русский текст.")
    assert not is_russian_text("This is an English sentence with Latin letters.")


def test_text_hash_ignores_whitespace_and_case():
    assert text_hash("Привет  мир") == text_hash("ПРИВЕТ\nМИР")


def test_is_child_page_only_matches_work_subpages():
    assert is_child_page("Книга", "Книга/Глава 1")
    assert not is_child_page("Книга", "Другая книга/Глава 1")
    assert not is_child_page("Книга", "Книга о природе")


def test_toc_detector_rejects_heading_lists():
    toc = "Введение\nГлава первая\nГлава вторая\nИстория\nЗаключение\nПримечания"
    assert is_toc_like(toc)


def test_toc_detector_keeps_prose():
    prose = (
        "Это первая большая фраза о природе и её удивительных явлениях. "
        "Здесь продолжается объяснение причин и последствий. "
        "Учёные исследуют эти процессы уже много лет. "
        "Полученные результаты помогают лучше понять окружающий мир."
    )
    assert not is_toc_like(prose)



def test_retryable_api_error_detects_temporary_wikisource_overload():
    assert is_retryable_api_error({
        "error": {"code": "cirrussearch-too-busy-error"}
    })
    assert is_retryable_api_error({"error": {"code": "maxlag"}})


def test_retryable_api_error_does_not_retry_permanent_api_errors():
    assert not is_retryable_api_error({
        "error": {"code": "unknown_action"}
    })
    assert not is_retryable_api_error({})



def test_api_request_uses_post_for_long_parameters(monkeypatch):
    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"query": {"pages": []}}'

    def fake_urlopen(request, timeout):
        assert request.full_url == collect_corpus.API_URL
        assert request.get_method() == "POST"
        assert b"titles=" in request.data
        assert timeout == 40
        return FakeResponse()

    monkeypatch.setattr(collect_corpus.urllib.request, "urlopen", fake_urlopen)
    payload = api_request({"action": "query", "titles": "A|B|C", "prop": "info"})
    assert payload == {"query": {"pages": []}}



def test_page_rejection_reason_reports_empty_and_short_pages():
    assert page_rejection_reason("", 100) == "empty"
    assert page_rejection_reason("Короткий текст", 100) == "too_short"


def test_page_rejection_reason_reports_non_russian_and_keeps_valid_prose():
    english = "This is a sufficiently long English text. " * 10
    russian = "Это достаточно длинный русский текст с полезной информацией. " * 5
    assert page_rejection_reason(english, 100) == "not_russian"
    assert page_rejection_reason(russian, 100) is None


def test_page_rejection_reason_reports_table_of_contents():
    toc = "Введение\nГлава первая\nГлава вторая\nИстория\nЗаключение\nПримечания"
    assert page_rejection_reason(toc, 10) == "table_of_contents"



def test_html_to_text_extracts_rendered_page_content_only():
    html = (
        "<html><body><div>outside text</div>"
        '<div class="mw-parser-output">'
        "<h1>Заголовок</h1><p>Первый абзац.</p>"
        '<span class="mw-editsection">[править]</span>'
        "<p>Второй абзац.</p></div>"
        "<footer>footer text</footer></body></html>"
    )
    text = html_to_text(html)
    assert "Заголовок" in text
    assert "Первый абзац." in text
    assert "Второй абзац." in text
    assert "outside text" not in text
    assert "footer text" not in text
    assert "[править]" not in text



def test_root_page_budget_leaves_existing_manifest_pages_out():
    pages = [
        {"pageid": 1, "title": "Старая книга"},
        {"pageid": 2, "title": "Новая книга 1"},
        {"pageid": 3, "title": "Новая книга 2"},
        {"pageid": 4, "title": "Новая книга 3"},
    ]
    manifest = {"1": {"pageid": 1, "file": "wikisource_1.txt"}}
    selected = select_new_root_pages(pages, manifest, limit=2)
    assert [page["pageid"] for page in selected] == [2, 3]


def test_root_page_budget_can_be_filled_with_new_roots():
    pages = [{"pageid": index} for index in range(1, 6)]
    selected = select_new_root_pages(pages, {}, limit=3)
    assert [page["pageid"] for page in selected] == [1, 2, 3]



def test_page_fetch_failure_is_recorded_and_skipped(monkeypatch):
    failures = []
    page = {"pageid": 123, "title": "Пробная книга"}

    def fail_fetch(page_id):
        assert page_id == 123
        raise RuntimeError("temporary connection reset")

    monkeypatch.setattr(collect_corpus, "fetch_rendered_page_text", fail_fetch)
    assert fetch_page_text_or_skip(page, failures) == ""
    assert len(failures) == 1
    assert failures[0]["pageid"] == 123
    assert failures[0]["title"] == "Пробная книга"
    assert "connection reset" in failures[0]["error"]
