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


def test_train_validation_split_does_not_leak_seed_variants():
    seeds = [
        {"id": f"seed_{index}", "category": "conversation", "prompt": f"Вопрос номер {index}?", "response": f"Это ответ номер {index}."}
        for index in range(10)
    ]
    records, _ = build_records(seeds, 100, random.Random(11))
    train, validation = split_by_seed(records, 0.2, random.Random(11))
    train_ids = {record["source_id"] for record in train}
    validation_ids = {record["source_id"] for record in validation}
    assert train and validation
    assert train_ids.isdisjoint(validation_ids)


def test_builder_is_reproducible():
    seeds = [
        {"id": "a", "category": "greetings", "prompt": "Привет!", "response": "Привет! Рад тебя видеть."},
        {"id": "b", "category": "science", "prompt": "Что такое атом?", "response": "Атом состоит из ядра и электронов."},
    ]
    first, _ = build_records(seeds, 100, random.Random(42))
    second, _ = build_records(seeds, 100, random.Random(42))
    assert [record["id"] for record in first] == [record["id"] for record in second]


def test_multiturn_dialogues_are_kept_as_complete_records():
    seeds = []
    dialogues = [{
        "id": "followup_1",
        "category": "conversation",
        "messages": [
            {"role": "user", "content": "Я хочу программировать."},
            {"role": "assistant", "content": "Здорово! Какой язык тебе интересен?"},
            {"role": "user", "content": "Python."},
            {"role": "assistant", "content": "Для начала изучи переменные, условия и циклы."},
        ],
    }]
    records, rejected = build_records(seeds, 10, random.Random(1), dialogues)
    assert len(records) == 1
    assert len(records[0]["messages"]) == 4
    assert validate_record(records[0])[0]


def test_validator_rejects_broken_role_order():
    record = {"messages": [
        {"role": "user", "content": "Привет!"},
        {"role": "user", "content": "Как дела?"},
    ]}
    assert validate_record(record) == (False, "invalid_message_roles")

from engine.data.build_dataset import DEFAULT_DIALOGUES, load_dialogue_records


def test_all_curated_starter_dialogues_pass_quality_checks():
    dialogues, rejected = load_dialogue_records(DEFAULT_DIALOGUES)
    assert len(dialogues) == 12
    assert not rejected
    assert all(validate_record(record)[0] for record in dialogues)


def test_validator_allows_short_technical_terms_and_math_answers():
    from engine.data.quality import is_reasonable_text

    assert is_reasonable_text("Python.")
    assert is_reasonable_text("8 × 7 = 56.")
    assert is_reasonable_text("Например, Chrome, Firefox, Edge и Safari.")
    assert not is_reasonable_text("Hello there, how are you?")
