from engine.data.collect_corpus import is_russian_text, normalize_text, text_hash


def test_normalize_text_collapses_whitespace():
    assert normalize_text("  Привет\\r\\n\\r\\n\\nмир  ") == "Привет\\n\\nмир"


def test_russian_text_filter_accepts_cyrillic_and_rejects_english():
    assert is_russian_text("Это достаточно длинный русский текст.")
    assert not is_russian_text("This is an English sentence with Latin letters.")


def test_text_hash_ignores_whitespace_and_case():
    assert text_hash("Привет  мир") == text_hash("ПРИВЕТ\\nМИР")
