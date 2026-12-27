from engine.data import audit_corpus


def test_inspect_text_accepts_clean_russian_prose():
    text = ("Это обычный русский текст для проверки качества корпуса. " * 8).strip()
    result = audit_corpus.inspect_text(text)
    assert result["characters"] == len(text)
    assert result["cyrillic_ratio"] > 0.9
    assert result["flags"] == []


def test_inspect_text_flags_short_and_noisy_content():
    result = audit_corpus.inspect_text("???" + "\\ufffd" + "а" * 10)
    assert "too_short" in result["flags"]
    assert "too_few_words" in result["flags"]
    assert "replacement_character" in result["flags"]
    assert "high_symbol_ratio" in result["flags"]
    assert "long_repeated_character_run" in result["flags"]


def test_audit_corpus_detects_duplicates_without_modifying_files(tmp_path):
    text = "Это достаточно длинный русский документ. " * 12
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_text(text, encoding="utf-8")
    second.write_text(text.replace(" ", "  "), encoding="utf-8")
    report = audit_corpus.audit_corpus(tmp_path)
    assert report["files_scanned"] == 2
    assert report["duplicate_files"] == 1
    assert report["files"][1]["duplicate_of"] == "first.txt"
    assert first.read_text(encoding="utf-8") == text
    assert second.read_text(encoding="utf-8") == text.replace(" ", "  ")


def test_audit_corpus_reports_unreadable_file(tmp_path):
    (tmp_path / "bad.txt").write_bytes(b"\\xff\\xfe\\xfa")
    report = audit_corpus.audit_corpus(tmp_path)
    assert report["unreadable_files"] == 1
    assert report["files"][0]["status"] == "unreadable"
