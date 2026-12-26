import random
from pathlib import Path

from engine.data.build_dialogues import build_dialogues, load_dialogue_seeds, split_by_seed
from engine.data.quality import validate_record


DEFAULT_SEEDS = Path("engine/data/dialogue_seeds.json")


def test_curated_dialogues_are_valid_and_multiturn():
    seeds = load_dialogue_seeds(DEFAULT_SEEDS)
    records, _ = build_dialogues(seeds, 100, random.Random(7))
    assert len(records) >= 20
    assert all(len(record["messages"]) >= 4 for record in records)
    assert all(validate_record(record)[0] for record in records)


def test_dialogue_bank_covers_multiple_conversation_topics():
    seeds = load_dialogue_seeds(DEFAULT_SEEDS)
    categories = {seed["category"] for seed in seeds}
    assert {"everyday_chat", "technology", "programming", "math", "conversation_skills", "creative"} <= categories


def test_dialogue_split_has_no_seed_leakage():
    seeds = [
        {"id": f"s{i}", "category": "chat", "messages": [
            {"role": "user", "content": f"Вопрос номер {i}?"},
            {"role": "assistant", "content": f"Это ответ номер {i}."},
            {"role": "user", "content": "Можешь пояснить?"},
            {"role": "assistant", "content": "Конечно, поясню подробнее."},
        ]}
        for i in range(10)
    ]
    records, _ = build_dialogues(seeds, 100, random.Random(1))
    train, validation = split_by_seed(records, 0.2, random.Random(1))
    assert {r["seed_id"] for r in train}.isdisjoint({r["seed_id"] for r in validation})


def test_quality_rejects_bad_roles_and_non_russian():
    bad = {"messages": [
        {"role": "user", "content": "Hello there"},
        {"role": "assistant", "content": "Hi there"},
    ]}
    assert not validate_record(bad)[0]
