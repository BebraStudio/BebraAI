import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ShlepaConfig:
    def __init__(
        self,
        vocab_size=8192,
        block_size=128,
        n_layer=6,
        n_head=6,
        n_embd=384,
        dropout=0.1,
    ):
        if vocab_size <= 0:
            raise ValueError("vocab_size должен быть положительным!")

        if block_size <= 0:
            raise ValueError("block_size должен быть положительным!")

        if n_layer <= 0:
            raise ValueError("n_layer должен быть положительным!")

        if n_head <= 0:
            raise ValueError("n_head должен быть положительным!")

        if n_embd <= 0:
            raise ValueError("n_embd должен быть положительным!")

        if n_embd % n_head != 0:
            raise ValueError(
                "Размер embedding должен делиться на число голов!"
            )

        if not 0.0 <= dropout < 1.0:
            raise ValueError(
                "Dropout должен находиться в диапазоне [0, 1)!"
            )

        self.vocab_size = vocab_size
        self.block_size = block_size
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_embd = n_embd
        self.dropout = dropout


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()

        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(norm + self.eps)

        return x * self.weight


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.dropout = config.dropout

        self.qkv = nn.Linear(
            config.n_embd,
            3 * config.n_embd,
            bias=False,
        )

        self.proj = nn.Linear(
            config.n_embd,
            config.n_embd,
            bias=False,
        )

        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        batch, seq_len, channels = x.shape

        qkv = self.qkv(x)

        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(
            batch,
            seq_len,
            self.n_head,
            self.head_dim,
        ).transpose(1, 2)

        k = k.view(
            batch,
            seq_len,
            self.n_head,
            self.head_dim,
        ).transpose(1, 2)

        v = v.view(
            batch,
            seq_len,
            self.n_head,
            self.head_dim,
        ).transpose(1, 2)

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )

        y = y.transpose(1, 2).contiguous().view(
            batch,
            seq_len,
            channels,
        )

        y = self.proj(y)

        return self.resid_dropout(y)


class SwiGLU(nn.Module):
    def __init__(self, config):
        super().__init__()

        hidden_dim = int(config.n_embd * 8 / 3)

        self.gate = nn.Linear(
            config.n_embd,
            hidden_dim,
            bias=False,
        )

        self.up = nn.Linear(
            config.n_embd,
            hidden_dim,
            bias=False,
        )

        self.down = nn.Linear(
            hidden_dim,
            config.n_embd,
            bias=False,
        )

        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = F.silu(self.gate(x)) * self.up(x)
        x = self.down(x)

        return self.dropout(x)


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.norm1 = RMSNorm(config.n_embd)
        self.attention = CausalSelfAttention(config)

        self.norm2 = RMSNorm(config.n_embd)
        self.mlp = SwiGLU(config)

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        x = x + self.mlp(self.norm2(x))

        return x


class ShlepaAI(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.config = config

        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.n_embd,
        )

        self.position_embedding = nn.Embedding(
            config.block_size,
            config.n_embd,
        )

        self.dropout = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(config)
            for _ in range(config.n_layer)
        ])

        self.final_norm = RMSNorm(config.n_embd)

        self.lm_head = nn.Linear(
            config.n_embd,
            config.vocab_size,
            bias=False,
        )

        # Общие веса входных и выходных токенов.
        self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)

        # Уменьшаем начальный масштаб residual-проекций.
        for name, param in self.named_parameters():
            if (
                name.endswith("proj.weight")
                or name.endswith("down.weight")
            ):
                nn.init.normal_(
                    param,
                    mean=0.0,
                    std=0.02 / math.sqrt(2 * config.n_layer),
                )

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            # lm_head разделяет веса с token_embedding.
            # Повторно их инициализировать не нужно.
            if module is self.lm_head:
                return

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02,
            )

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02,
            )

    def forward(self, tokens, targets=None):
        if tokens.ndim != 2:
            raise ValueError(
                "tokens должен иметь форму [batch, sequence]!"
            )

        if tokens.dtype != torch.long:
            raise TypeError(
                "tokens должен иметь dtype torch.long!"
            )

        batch, seq_len = tokens.shape

        if batch <= 0 or seq_len <= 0:
            raise ValueError(
                "Пустые batch или sequence недопустимы!"
            )

        if seq_len > self.config.block_size:
            raise ValueError(
                f"Последовательность {seq_len} превышает "
                f"контекст {self.config.block_size}!"
            )

        if targets is not None:
            if targets.shape != tokens.shape:
                raise ValueError(
                    "targets должен иметь ту же форму, что и tokens!"
                )

            if targets.dtype != torch.long:
                raise TypeError(
                    "targets должен иметь dtype torch.long!"
                )

            if targets.device != tokens.device:
                raise ValueError(
                    "tokens и targets должны находиться на одном устройстве!"
                )

        positions = torch.arange(
            seq_len,
            device=tokens.device,
        )

        token_embeddings = self.token_embedding(tokens)

        position_embeddings = self.position_embedding(positions)

        x = self.dropout(
            token_embeddings + position_embeddings
        )

        for block in self.blocks:
            x = block(x)

        x = self.final_norm(x)

        logits = self.lm_head(x)

        loss = None

        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )

        return logits, loss

    def count_parameters(self):
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )
