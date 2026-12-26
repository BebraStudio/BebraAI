"""A decoder-only Transformer built specifically for Shlepa."""
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

from .config import ShlepaConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_float = x.float()
        normalized = x_float * torch.rsqrt(
            x_float.pow(2).mean(dim=-1, keepdim=True) + self.eps
        )
        return (normalized * self.weight.float()).to(dtype=x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, theta: float) -> None:
        super().__init__()
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2).float() / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype):
        positions = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        frequencies = torch.outer(positions, self.inv_freq.to(device))
        embedding = torch.cat((frequencies, frequencies), dim=-1)
        return (
            embedding.cos().to(dtype=dtype)[None, None],
            embedding.sin().to(dtype=dtype)[None, None],
        )


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos + rotate_half(x) * sin


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ShlepaConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.out = nn.Linear(config.d_model, config.d_model, bias=False)
        self.dropout = config.dropout
        self.rope = RotaryEmbedding(self.head_dim, config.rope_theta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, width = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        def split_heads(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.view(
                batch, seq_len, self.n_heads, self.head_dim
            ).transpose(1, 2)

        q, k, v = split_heads(q), split_heads(k), split_heads(v)
        cos, sin = self.rope(seq_len, x.device, q.dtype)
        q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
        attended = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        attended = attended.transpose(1, 2).contiguous().view(
            batch, seq_len, width
        )
        return self.out(attended)


class SwiGLU(nn.Module):
    def __init__(self, config: ShlepaConfig) -> None:
        super().__init__()
        self.gate = nn.Linear(config.d_model, config.intermediate_size, bias=False)
        self.up = nn.Linear(config.d_model, config.intermediate_size, bias=False)
        self.down = nn.Linear(config.intermediate_size, config.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class TransformerBlock(nn.Module):
    def __init__(self, config: ShlepaConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.mlp_norm = RMSNorm(config.d_model)
        self.mlp = SwiGLU(config)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(self.attn(self.attn_norm(x)))
        x = x + self.dropout(self.mlp(self.mlp_norm(x)))
        return x


class ShlepaModel(nn.Module):
    def __init__(self, config: Optional[ShlepaConfig] = None) -> None:
        super().__init__()
        self.config = config or ShlepaConfig()
        self.token_embeddings = nn.Embedding(
            self.config.vocab_size, self.config.d_model
        )
        self.blocks = nn.ModuleList(
            TransformerBlock(self.config) for _ in range(self.config.n_layers)
        )
        self.final_norm = RMSNorm(self.config.d_model)
        self.lm_head = nn.Linear(
            self.config.d_model, self.config.vocab_size, bias=False
        )
        if self.config.tie_embeddings:
            self.lm_head.weight = self.token_embeddings.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self, trainable_only: bool = True) -> int:
        return sum(
            p.numel() for p in self.parameters()
            if not trainable_only or p.requires_grad
        )

    def forward(self, input_ids: torch.Tensor,
                targets: Optional[torch.Tensor] = None):
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.size(1) > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {input_ids.size(1)} exceeds "
                f"max_seq_len={self.config.max_seq_len}"
            )
        x = self.token_embeddings(input_ids)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            if targets.shape != input_ids.shape:
                raise ValueError("targets must have the same shape as input_ids")
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 64,
                 temperature: float = 0.8, top_k: Optional[int] = 50,
                 eos_token_id: Optional[int] = None) -> torch.Tensor:
        if temperature <= 0:
            raise ValueError("temperature must be greater than zero")
        self.eval()
        for _ in range(max_new_tokens):
            context = input_ids[:, -self.config.max_seq_len:]
            logits, _ = self(context)
            next_logits = logits[:, -1, :] / temperature
            if top_k is not None:
                k = min(top_k, next_logits.size(-1))
                threshold = torch.topk(next_logits, k).values[:, -1, None]
                next_logits = next_logits.masked_fill(
                    next_logits < threshold, -float("inf")
                )
            next_token = torch.multinomial(
                F.softmax(next_logits, dim=-1), num_samples=1
            )
            input_ids = torch.cat((input_ids, next_token), dim=1)
            if eos_token_id is not None and torch.all(next_token == eos_token_id):
                break
        return input_ids

    def save_checkpoint(self, path: str) -> None:
        torch.save(
            {"config": self.config.to_dict(), "model": self.state_dict()}, path
        )

    @classmethod
    def from_checkpoint(cls, path: str, map_location: str = "cpu"):
        checkpoint = torch.load(
            path, map_location=map_location, weights_only=True
        )
        model = cls(ShlepaConfig.from_dict(checkpoint["config"]))
        model.load_state_dict(checkpoint["model"])
        return model


if __name__ == "__main__":
    config = ShlepaConfig()
    model = ShlepaModel(config)
    print("Shlepa-0.1 architecture smoke test")
    print(f"Parameters: {model.count_parameters():,}")
    sample = torch.randint(0, config.vocab_size, (2, 32))
    logits, loss = model(sample, sample)
    print(f"Logits: {tuple(logits.shape)}")
    print(f"Loss: {loss.item():.4f}")
