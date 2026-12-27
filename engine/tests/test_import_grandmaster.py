from __future__ import annotations

import unittest

from engine.data import import_grandmaster as importer


class FakeTokenizer:
    def encode(self, text: str) -> list[int]:
        return list(text)


class GrandMasterImporterTests(unittest.TestCase):
    def test_extracts_simple_conversation(self):
        messages, reason = importer.extract_messages([
            {"role": "user", "content": "Объясни, что такое атом."},
            {"role": "assistant", "content": "Атом — мельчайшая частица химического элемента."},
        ])
        self.assertIsNone(reason)
        self.assertEqual([m["role"] for m in messages], ["user", "assistant"])

    def test_drops_initial_system_message(self):
        messages, reason = importer.extract_messages([
            {"role": "system", "content": "Ты помощник."},
            {"role": "user", "content": "Что такое атом?"},
            {"role": "assistant", "content": "Атом — частица химического элемента."},
        ])
        self.assertIsNone(reason)
        self.assertEqual(len(messages), 2)

    def test_rejects_unknown_role(self):
        messages, reason = importer.extract_messages([
            {"role": "user", "content": "Вопрос достаточно длинный?"},
            {"role": "tool", "content": "Результат"},
        ])
        self.assertIsNone(messages)
        self.assertEqual(reason, "unknown_role")

    def test_rejects_unpaired_turn(self):
        messages, reason = importer.extract_messages([
            {"role": "user", "content": "Первый вопрос?"},
            {"role": "assistant", "content": "Первый ответ."},
            {"role": "user", "content": "Второй вопрос?"},
        ])
        self.assertIsNone(messages)
        self.assertEqual(reason, "conversation_must_end_with_assistant")

    def test_accepts_valid_multiturn_conversation(self):
        messages, reason = importer.extract_messages([
            {"role": "user", "content": "Что такое атом?"},
            {"role": "assistant", "content": "Атом — частица химического элемента."},
            {"role": "user", "content": "А из чего он состоит?"},
            {"role": "assistant", "content": "Из ядра и электронной оболочки."},
        ])
        self.assertIsNone(reason)
        self.assertEqual(len(messages), 4)

    def test_rejects_over_context_example(self):
        messages = [
            {"role": "user", "content": "Объясни подробно физику. " * 20},
            {"role": "assistant", "content": "Физика изучает природу. " * 20},
        ]
        reason = importer.validate_messages(messages, FakeTokenizer(), 20)
        self.assertEqual(reason, "too_many_tokens")

    def test_cluster_groups_never_cross_splits(self):
        records = [
            {"group_id": "cluster:1", "id": "a"},
            {"group_id": "cluster:1", "id": "b"},
            {"group_id": "cluster:2", "id": "c"},
            {"group_id": "cluster:3", "id": "d"},
            {"group_id": "cluster:4", "id": "e"},
        ]
        train, validation = importer.split_by_group(records, 0.25, 42)
        train_groups = {item["group_id"] for item in train}
        validation_groups = {item["group_id"] for item in validation}
        self.assertFalse(train_groups & validation_groups)
        self.assertEqual(train_groups | validation_groups, {
            "cluster:1", "cluster:2", "cluster:3", "cluster:4"
        })

    def test_split_is_deterministic(self):
        records = [{"group_id": f"cluster:{i}"} for i in range(10)]
        first = importer.split_by_group(records, 0.2, 42)
        second = importer.split_by_group(records, 0.2, 42)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
