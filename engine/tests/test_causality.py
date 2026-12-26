import torch

from engine.shlepa.config import ShlepaConfig
from engine.shlepa.model import ShlepaModel


def test_future_tokens_do_not_change_earlier_logits():
    torch.manual_seed(7)
    config = ShlepaConfig(
        vocab_size=64, max_seq_len=16, n_layers=2,
        d_model=32, n_heads=4, intermediate_size=64,
    )
    model = ShlepaModel(config).eval()
    first = torch.tensor([[1, 2, 3, 4, 5]])
    changed_future = torch.tensor([[1, 2, 3, 40, 41]])
    logits_a, _ = model(first)
    logits_b, _ = model(changed_future)
    torch.testing.assert_close(logits_a[:, :3], logits_b[:, :3])
