from __future__ import annotations

import unittest

import torch

from engine.shlepa.train import encode_record, make_scheduler


class TinyTokenizer:
    bos_token_id = 2
    special_token_ids = {"<end_turn>": 7}
    role_ids = {"<system>": 4, "<user>": 5, "<assistant>": 6}

    def _get_id(self, token: str) -> int:
        return self.role_ids[token]

    def encode(self, text: str) -> list[int]:
        return [10 + len(text)]


class SftTrainerTests(unittest.TestCase):
    def test_encode_record_masks_user_tokens_and_trains_assistant_end_token(self):
        tokenizer = TinyTokenizer()
        encoded = encode_record(
            {
                "messages": [
                    {"role": "user", "content": "Вопрос"},
                    {"role": "assistant", "content": "Ответ"},
                ]
            },
            tokenizer,
            max_length=32,
        )
        self.assertIsNotNone(encoded)
        # Input positions predict the next token. User text and the assistant
        # role marker are masked; assistant text and its end marker are targets.
        self.assertEqual(encoded["targets"][0], -100)  # user role
        self.assertEqual(encoded["targets"][1], -100)  # user content
        self.assertEqual(encoded["targets"][2], -100)  # user end marker
        self.assertEqual(encoded["targets"][3], -100)  # assistant role
        self.assertEqual(encoded["targets"][4], 15)    # assistant content
        self.assertEqual(encoded["targets"][5], 7)     # assistant end marker

    def test_encode_record_skips_records_without_assistant_targets(self):
        encoded = encode_record(
            {"messages": [{"role": "user", "content": "Только вопрос"}]},
            TinyTokenizer(),
            max_length=32,
        )
        self.assertIsNone(encoded)

    def test_encode_record_respects_maximum_sequence_length(self):
        encoded = encode_record(
            {
                "messages": [
                    {"role": "user", "content": "Вопрос"},
                    {"role": "assistant", "content": "Ответ"},
                ]
            },
            TinyTokenizer(),
            max_length=3,
        )
        self.assertIsNone(encoded)

    def test_scheduler_warms_up_then_decays(self):
        parameter = torch.nn.Parameter(torch.tensor(1.0))
        optimizer = torch.optim.SGD([parameter], lr=1.0)
        scheduler = make_scheduler(
            optimizer, total_steps=10, warmup_steps=2, min_lr_ratio=0.1
        )
        rates = [optimizer.param_groups[0]["lr"]]
        for _ in range(10):
            optimizer.step()
            scheduler.step()
            rates.append(optimizer.param_groups[0]["lr"])
        self.assertLess(rates[0], rates[1])
        self.assertGreater(rates[1], rates[3])
        self.assertAlmostEqual(rates[-1], 0.1, places=5)


if __name__ == "__main__":
    unittest.main()
