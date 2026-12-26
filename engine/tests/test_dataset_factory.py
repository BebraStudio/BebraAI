import random

from engine.data.build_dataset import build_records, split_by_seed
from engine.data.quality import validate_record


def test_builder_creates_valid_unique_russian_records():
    seeds = [
        {"id": "a", "category": "greetings", "prompt": "Привет!", "response": "Привет! Рад тебя видеть."},
        {"id": "b", "category": "science", "prompt": "Что такое атом?", "response": "Атом состоит из ядра и электронов."},
    ]
    records, rejected = build_records(seeds, 100, random.Random(7))
    assert records
    assert len({record["id"] for record in records}) == len(records)
    assert all(validate_record(record)[0] for record in records)


def test_train_validation_split_does_not_leak_seed_paraphrases():
    seeds = [
        {"id": f"seed_{index}", "category": "conversation", "prompt": f"Вопрос номер {index}?", "response": f"Это ответ номер {index}."}
        for index in range(10)
    ]
    records, _ = build_records(seeds, 100, random.Random(11))
    train, validation = split_by_seed(records, 0.2, random.Random(11))
    train_ids = {record["seed_id"] for record in train}
    validation_ids = {record["seed_id"] for record in validation}
    assert train
    assert validation
    assert train_ids.isdisjoint(validation_ids)


def test_builder_is_reproducible():
    seeds = [
        {"id": "a", "category": "greetings", "prompt": "Привет!", "response": "Привет! Рад тебя видеть."},
        {"id": "b", "category": "science", "prompt": "Что такое атом?", "response": "Атом состоит из ядра и электронов."},
    ]
    first, _ = build_records(seeds, 100, random.Random(42))
    second, _ = build_records(seeds, 100, random.Random(42))
    assert [record["id"] for record in first] == [record["id"] for record in second]
