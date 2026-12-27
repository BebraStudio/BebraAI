from engine.data import collect_open_corpus


def test_normalize_and_russian_filter():
    assert collect_open_corpus.normalize_text("  Привет\r\n\r\nмир ") == "Привет\n\nмир"
    assert collect_open_corpus.is_russian_text("Это русский текст.")
    assert not collect_open_corpus.is_russian_text("This is English only.")


def test_parse_conllu_uses_text_comments_and_groups_sentences():
    raw = "# sent_id = 1\n# text = Привет, мир!\n1\tПривет\tпривет\tINTJ\n\n# sent_id = 2\n# text = Как дела?\n1\tКак\tкак\tADV\n"
    assert collect_open_corpus.parse_conllu_documents(raw, sentences_per_document=1) == [
        "Привет, мир!", "Как дела?"
    ]


def test_text_hash_ignores_whitespace():
    assert collect_open_corpus.text_hash("Привет  мир") == collect_open_corpus.text_hash("Привет\nмир")
