import tempfile
from pathlib import Path

import torch

from engine.shlepa.config import ShlepaConfig
from engine.shlepa.model import ShlepaModel


def tiny_config():
    return ShlepaConfig(
        vocab_size=128, max_seq_len=32, n_layers=2,
        d_model=32, n_heads=4, intermediate_size=64,
    )


def test_forward_shapes_and_loss():
    model = ShlepaModel(tiny_config())
    tokens = torch.randint(0, 128, (2, 12))
    logits, loss = model(tokens, tokens)
    assert logits.shape == (2, 12, 128)
    assert loss is not None and torch.isfinite(loss)


def test_model_rejects_long_context():
    model = ShlepaModel(tiny_config())
    tokens = torch.randint(0, 128, (1, 33))
    try:
        model(tokens)
    except ValueError as error:
        assert "max_seq_len" in str(error)
    else:
        raise AssertionError("Expected overlength sequence to fail")


def test_checkpoint_roundtrip():
    model = ShlepaModel(tiny_config())
    tokens = torch.randint(0, 128, (1, 8))
    expected, _ = model(tokens)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.pt"
        model.save_checkpoint(str(path))
        restored = ShlepaModel.from_checkpoint(str(path))
    actual, _ = restored(tokens)
    torch.testing.assert_close(actual, expected)


def test_tied_embeddings_are_one_parameter():
    model = ShlepaModel(tiny_config())
    assert model.lm_head.weight.data_ptr() == model.token_embeddings.weight.data_ptr()


def test_first_model_parameter_count():
    model = ShlepaModel()
    assert model.count_parameters() == 23_173_632
