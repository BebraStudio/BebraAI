"""Train and load Shlepa's own byte-level BPE tokenizer."""
from pathlib import Path
from typing import Iterable

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = [
    "<pad>", "<unk>", "<bos>", "<eos>",
    "<system>", "<user>", "<assistant>", "<end_turn>",
]


class ShlepaTokenizer:
    def __init__(self, tokenizer: Tokenizer) -> None:
        self._tokenizer = tokenizer
        self.pad_token_id = self._get_id("<pad>")
        self.unk_token_id = self._get_id("<unk>")
        self.bos_token_id = self._get_id("<bos>")
        self.eos_token_id = self._get_id("<eos>")
        self.special_token_ids = {
            token: self._get_id(token) for token in SPECIAL_TOKENS
        }

    def _get_id(self, token: str) -> int:
        token_id = self._tokenizer.token_to_id(token)
        if token_id is None:
            raise ValueError(f"Missing required special token: {token}")
        return token_id

    @classmethod
    def train(cls, files: Iterable[str | Path], vocab_size: int = 8192,
              min_frequency: int = 2):
        paths = [str(Path(path)) for path in files]
        if not paths:
            raise ValueError("No training text files were supplied")
        for path in paths:
            if not Path(path).is_file():
                raise FileNotFoundError(path)
        tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=True,
        )
        tokenizer.train(paths, trainer)
        return cls(tokenizer)

    @classmethod
    def from_file(cls, path: str | Path):
        return cls(Tokenizer.from_file(str(path)))

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        self._tokenizer.save(str(destination))

    def encode(self, text: str, add_bos: bool = False,
               add_eos: bool = False) -> list[int]:
        ids = self._tokenizer.encode(text).ids
        if add_bos:
            ids.insert(0, self.bos_token_id)
        if add_eos:
            ids.append(self.eos_token_id)
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self._tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    @property
    def vocab_size(self) -> int:
        return self._tokenizer.get_vocab_size()


def find_text_files(directory: str | Path) -> list[Path]:
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Input directory does not exist: {root}")
    return sorted(p for p in root.rglob("*.txt") if p.is_file())
