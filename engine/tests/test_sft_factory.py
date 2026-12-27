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


class MixedProvider(sft_factory.Provider):
    name = "fake"

    def generate(self, prompt: str, system: str) -> str:
        if prompt.startswith("Объясни"):
            return "Ответ оборвался,"
        return "Это законченный и понятный ответ на вопрос."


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

    def test_quality_reports_specific_text_rejection(self):
        self.assertEqual(
            sft_factory.validate_record(sft_factory.record_for(
                {"id": "x", "source_id": "s", "category": "general",
                 "prompt": "Что такое компьютер?"},
                "This is an English sentence.", "fake"
            )),
            (False, "bad_assistant_text:insufficient_cyrillic"),
        )

    def test_incomplete_assistant_ending_is_rejected(self):
        record = sft_factory.record_for(
            {"id": "x", "source_id": "s", "category": "general",
             "prompt": "Что такое компьютер?"},
            "Компьютер — это устройство,", "fake"
        )
        self.assertEqual(
            sft_factory.validate_record(record),
            (False, "incomplete_assistant_ending"),
        )

    def test_factory_writes_full_rejected_answer_and_reason(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            seeds = root / "seeds.json"
            seeds.write_text(json.dumps([{
                "id": "science_1", "category": "science",
                "prompt": "Что такое атом?", "response": "Эталонный ответ."
            }], ensure_ascii=False), encoding="utf-8")
            args = sft_factory.argparse.Namespace(
                seeds=seeds, output=root / "output", target=4,
                seed=7, providers="fake", reviewer=None,
                validation_ratio=0.15, delay=0, resume=False,
            )
            with patch.dict(sft_factory.PROVIDER_TYPES, {"fake": MixedProvider}):
                report = sft_factory.build_dataset(args)
            rejected = [
                json.loads(line)
                for line in (args.output / "rejected.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(report["accepted"], 3)
            self.assertEqual(len(rejected), 1)
            self.assertEqual(rejected[0]["reason"], "incomplete_assistant_ending")
            self.assertEqual(rejected[0]["answer"], "Ответ оборвался,")

    def test_http_provider_requires_api_key(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(sft_factory.ProviderError):
                sft_factory.OpenAICompatibleProvider()


if __name__ == "__main__":
    unittest.main()
