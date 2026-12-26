"""Configuration for the first Shlepa model."""
from dataclasses import asdict, dataclass


@dataclass
class ShlepaConfig:
    vocab_size: int = 8192
    max_seq_len: int = 512
    n_layers: int = 6
    d_model: int = 512
    n_heads: int = 8
    intermediate_size: int = 1376
    dropout: float = 0.0
    rope_theta: float = 10000.0
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.d_model % 2:
            raise ValueError("d_model must be even for RoPE")
        dimensions = (self.vocab_size, self.max_seq_len, self.n_layers,
                      self.d_model, self.n_heads, self.intermediate_size)
        if min(dimensions) <= 0:
            raise ValueError("Model dimensions must be positive")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> "ShlepaConfig":
        return cls(**values)
