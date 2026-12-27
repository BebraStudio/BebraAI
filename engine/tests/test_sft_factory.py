from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from engine.data import sft_factory


class FakeProvider(sft_factory.Provider):
    name = "fake"

    def generate(self, prompt: str, system: str) -> str:
        return "Это понятный ответ на заданный вопрос."


class SftFactoryTests(unittest.TestCase):
    def test_make_tasks_keeps_source_identity(self):
        seeds = [{
            "id": "science_1", "category": "science",
            "prompt": "Почему небо голубое?", "reference": "Из-за рассеяния света.",
        }]
        tasks = sft_factory.make_tasks(seeds, 10, 7)
        self.assertEqual(len(tasks), 4)
        self.assertEqual({item["source_id"] for item in tasks}, {"science_1"})

    def test_split_keeps_same_seed_in_one_partition(self):
        records = [
            {"source_id": "a", "id": "a1"},
            {"source_id": "a", "id": "a2"},
            {"source_id": "b", "id": "b1"},
            {"source_id": "c", "id": "c1"},
        ]
        train, validation = sft_factory.split_by_source(records, 0.34, 3)
        train_sources = {r["source_id"] for r in train}
        validation_sources = {r["source_id"] for r in validation}
        self.assertFalse(train_sources & validation_sources)
        self.assertEqual(train_sources | validation_sources, {"a", "b", "c"})

    def test_parse_review(self):
        self.assertEqual(
            sft_factory.parse_review('{"pass": true, "score": 5, "reason": "ok"}'),
            (True, 5, "ok"),
        )
        self.assertFalse(sft_factory.parse_review("not json")[0])

    def test_record_matches_sft_trainer_format(self):
        task = {"id": "x", "source_id": "seed_x", "category": "science",
                "prompt": "Что такое атом?"}
        record = sft_factory.record_for(task, "Атом состоит из ядра и электронов.", "fake")
        valid, reason = sft_factory.validate_record(record)
        self.assertTrue(valid, reason)
        self.assertEqual([m["role"] for m in record["messages"]], ["user", "assistant"])

    def test_http_provider_requires_api_key(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(sft_factory.ProviderError):
                sft_factory.OpenAICompatibleProvider()


if __name__ == "__main__":
    unittest.main()
