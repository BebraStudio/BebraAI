from pathlib import Path

from engine.shlepa.pretrain import (
    encode_documents,
    find_documents,
    make_blocks,
    split_documents,
)


class FakeTokenizer:
    eos_token_id = 3

    def encode(self, text):
        return [ord(char) % 50 + 10 for char in text]


def test_find_documents_splits_blank_line_separated_text(tmp_path: Path):
    source = tmp_path / "corpus.txt"
    source.write_text("Первый документ.\n\nВторой документ.\n", encoding="utf-8")
    assert find_documents([source]) == ["Первый документ.", "Второй документ."]


def test_encode_documents_appends_end_of_document_token():
    encoded = encode_documents(["кот", "пёс"], FakeTokenizer())
    assert len(encoded) == 2
    assert encoded[0][-1] == 3
    assert encoded[1][-1] == 3


def test_split_documents_keeps_validation_documents_separate():
    docs = [[i, 3] for i in range(10)]
    train, validation = split_documents(docs, 0.2, seed=7)
    assert train and validation
    assert not ({tuple(x) for x in train} & {tuple(x) for x in validation})
    assert len(train) + len(validation) == len(docs)


def test_make_blocks_creates_next_token_windows_and_drops_incomplete_tail():
    blocks = make_blocks([[1, 2, 3], [4, 5, 6, 7]], sequence_length=2)
    assert blocks == [[1, 2, 3], [4, 5, 6]]
