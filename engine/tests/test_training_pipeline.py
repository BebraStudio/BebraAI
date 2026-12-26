import json
from pathlib import Path

from engine.data.prepare_corpus import prepare_corpus
from engine.shlepa.train import encode_record, make_collate


class FakeTokenizer:
    bos_token_id = 2
    pad_token_id = 0
    special_token_ids = {"<end_turn>": 7}

    def _get_id(self, token):
        return {"<system>": 4, "<user>": 5, "<assistant>": 6}[token]

    def encode(self, text):
        return [10 + (ord(char) % 20) for char in text]


def test_encode_record_masks_user_tokens_and_trains_assistant_tokens():
    tokenizer = FakeTokenizer()
    record = {"messages": [
        {"role": "user", "content": "Привет"},
        {"role": "assistant", "content": "Здравствуй"},
    ]}
    encoded = encode_record(record, tokenizer, 128)
    assert encoded is not None
    assert len(encoded["input_ids"]) == len(encoded["targets"])
    assert any(value != -100 for value in encoded["targets"])
    # The user text itself is never a supervised target.
    assert encoded["targets"][0] == -100


def test_collate_pads_inputs_and_masks_padding():
    collate = make_collate(0)
    inputs, targets = collate([
        {"input_ids": [2, 5, 6], "targets": [-100, 8, 9]},
        {"input_ids": [2, 5], "targets": [-100, 7]},
    ])
    assert inputs.tolist() == [[2, 5, 6], [2, 5, 0]]
    assert targets.tolist() == [[-100, 8, 9], [-100, 7, -100]]


def _write_dataset(path: Path, messages: list[dict]) -> None:
    path.write_text(
        json.dumps({"messages": messages}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def test_prepare_corpus_exports_unique_utf8_messages(tmp_path: Path):
    source = tmp_path / "train.jsonl"
    _write_dataset(source, [
        {"role": "user", "content": "Привет!"},
        {"role": "assistant", "content": "Здравствуй!"},
        {"role": "user", "content": "Привет!"},
    ])
    output = tmp_path / "corpus"
    files, messages = prepare_corpus([source], output)
    assert files == 1
    assert messages == 2
    content = (output / "corpus.txt").read_text(encoding="utf-8")
    assert "Привет!" in content and "Здравствуй!" in content


def test_prepare_corpus_combines_datasets_with_same_filename(tmp_path: Path):
    conversations = tmp_path / "conversations" / "train.jsonl"
    starter = tmp_path / "starter" / "train.jsonl"
    conversations.parent.mkdir()
    starter.parent.mkdir()
    _write_dataset(conversations, [
        {"role": "user", "content": "Сообщение из диалогов"},
    ])
    _write_dataset(starter, [
        {"role": "assistant", "content": "Сообщение из стартового набора"},
    ])

    output = tmp_path / "corpus"
    files, messages = prepare_corpus([conversations, starter], output)

    assert files == 1
    assert messages == 2
    content = (output / "corpus.txt").read_text(encoding="utf-8")
    assert "Сообщение из диалогов" in content
    assert "Сообщение из стартового набора" in content
    assert len(list(output.glob("*.txt"))) == 1
