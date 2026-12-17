import torch
import torch.nn as nn
from torch.nn import functional as F


class ShlepaConfig:
    """Настройки нейросети Шлёпа."""

    vocab_size = 512
    block_size = 128
    n_embd = 256
    n_head = 4
    n_layer = 4
    dropout = 0.1


class SelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()

        assert config.n_embd % config.n_head == 0

        self.attention = nn.MultiheadAttention(
            config.n_embd,
            config.n_head,
            dropout=config.dropout,
            batch_first=True,
        )

        self.register_buffer(
            "mask",
            torch.triu(
                torch.ones(config.block_size, config.block_size),
                diagonal=1,
            ).bool(),
        )

    def forward(self, x):
        length = x.size(1)

        output, _ = self.attention(
            x,
            x,
            x,
            attn_mask=self.mask[:length, :length],
            need_weights=False,
        )

        return output


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.ln1 = nn.LayerNorm(config.n_embd)
        self.attention = SelfAttention(config)

        self.ln2 = nn.LayerNorm(config.n_embd)

        self.feed_forward = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.GELU(),
            nn.Linear(4 * config.n_embd, config.n_embd),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        x = x + self.feed_forward(self.ln2(x))
        return x


class ShlepaAI(nn.Module):
    def __init__(self, config=None):
        super().__init__()

        self.config = config or ShlepaConfig()

        self.token_embedding = nn.Embedding(
            self.config.vocab_size,
            self.config.n_embd,
        )

        self.position_embedding = nn.Embedding(
            self.config.block_size,
            self.config.n_embd,
        )

        self.blocks = nn.Sequential(
            *[
                TransformerBlock(self.config)
                for _ in range(self.config.n_layer)
            ]
        )

        self.final_norm = nn.LayerNorm(self.config.n_embd)

        self.output_head = nn.Linear(
            self.config.n_embd,
            self.config.vocab_size,
            bias=False,
        )

    def forward(self, tokens, targets=None):
        batch_size, sequence_length = tokens.shape

        if sequence_length > self.config.block_size:
            raise ValueError("Последовательность слишком длинная!")

        positions = torch.arange(
            sequence_length,
            device=tokens.device,
        )

        x = (
            self.token_embedding(tokens)
            + self.position_embedding(positions)
        )

        x = self.blocks(x)
        x = self.final_norm(x)

        logits = self.output_head(x)

        loss = None

        if targets is not None:
            if targets.shape != tokens.shape:
                raise ValueError("Размер targets должен совпадать с размером tokens.")

            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )

        return logits, loss
