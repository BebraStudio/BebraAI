from __future__ import annotations

import json
from pathlib import Path

import pytest

from engine.data.clean_corpus import build_clean_corpus, clean_repeated_punctuation


def _write_report(root: Path, entries: list[dict]) -> Path:
    report = root / "audit_report.json"
    report.write_text(json.dumps({"files": entries}), encoding="utf-8")
    return report


def test_clean_repeated_punctuation_preserves_words_and_limits_runs():
    text = "Привет!!!!!!!! Как дела???????? зззззззззз"
    cleaned = clean_repeated_punctuation(text)
    assert cleaned == "Привет!!! Как дела??? зззззззззз"


def test_build_clean_corpus_copies_ok_and_safely_cleans_taiga(tmp_path):
    root = tmp_path / "pretrain"
    taiga = root / "open_collected" / "taiga_example.txt"
    good = root / "collected" / "good.txt"
    taiga.parent.mkdir(parents=True)
    good.parent.mkdir(parents=True)

    taiga_text = ("Это нормальный русский текст для обучающего корпуса. " * 12)
    taiga.write_text(taiga_text + "!!!!!!!!!!!!", encoding="utf-8")
    good_text = "Хороший проверенный текст. " * 12
    good.write_text(good_text, encoding="utf-8")

    report = _write_report(root, [
        {"file": "collected/good.txt", "status": "ok", "flags": []},
        {"file": "open_collected/taiga_example.txt", "status": "review",
         "flags": ["long_repeated_character_run"]},
    ])
    output = root / "cleaned"
    result = build_clean_corpus(root, report, output)

    assert result["files_copied"] == 2
    assert result["files_cleaned"] == 1
    assert (output / "collected" / "good.txt").read_text(encoding="utf-8") == good_text
    assert (output / "open_collected" / "taiga_example.txt").read_text(
        encoding="utf-8"
    ).endswith("!!!")
    assert taiga.read_text(encoding="utf-8").endswith("!!!!!!!!!!!!")


def test_build_clean_corpus_skips_manual_review_and_letter_runs(tmp_path):
    root = tmp_path / "pretrain"
    (root / "open_collected").mkdir(parents=True)
    (root / "collected").mkdir()
    letter_noise = "Это длинный русский документ. " * 12 + "ззззззззззз"
    (root / "open_collected" / "taiga_letters.txt").write_text(
        letter_noise, encoding="utf-8"
    )
    (root / "collected" / "old_book.txt").write_text(
        "Содержимое старой книги. " * 12, encoding="utf-8"
    )
    report = _write_report(root, [
        {"file": "open_collected/taiga_letters.txt", "status": "review",
         "flags": ["long_repeated_character_run"]},
        {"file": "collected/old_book.txt", "status": "review",
         "flags": ["high_symbol_ratio"]},
    ])

    result = build_clean_corpus(root, report, root / "cleaned")
    assert result["files_copied"] == 0
    assert result["files_skipped"] == 2
    assert not (root / "cleaned" / "open_collected" / "taiga_letters.txt").exists()


def test_build_clean_corpus_refuses_to_overwrite_output(tmp_path):
    root = tmp_path / "pretrain"
    root.mkdir()
    report = _write_report(root, [])
    output = root / "cleaned"
    output.mkdir()
    with pytest.raises(FileExistsError):
        build_clean_corpus(root, report, output)
