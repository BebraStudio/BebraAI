"""Простой символьный токенизатор для первой версии Шлёпы.

Словарь строится по обучающему тексту. Поэтому сначала создаём токенизатор,
а затем передаём tokenizer.vocab_size в ShlepaConfig.
"""

import json
from pathlib import Path


class CharacterTokenizer:
    """Преобразует текст в ID символов и обратно."""

    UNK_TOKEN = "<unk>"

    def __init__(self, characters):
        unique_characters = sorted(set(characters))
        self.itos = [self.UNK_TOKEN, *unique_characters]
        self.stoi = {character: index for index, character in enumerate(self.itos)}

    @classmethod
    def from_text(cls, text):
        """Создаёт словарь на основе обучающего текста."""
        if not text:
            raise ValueError("Нельзя создать токенизатор по пустому тексту.")
        return cls(text)

    @property
    def vocab_size(self):
        """Количество токенов в словаре, включая <unk>."""
        return len(self.itos)

    def encode(self, text):
        """Преобразует строку в список числовых ID."""
        unknown_id = self.stoi[self.UNK_TOKEN]
        return [self.stoi.get(character, unknown_id) for character in text]

    def decode(self, token_ids):
        """Преобразует ID обратно в строку."""
        result = []

        for token_id in token_ids:
            token_id = int(token_id)

            if token_id < 0 or token_id >= self.vocab_size:
                raise ValueError(f"Неизвестный ID токена: {token_id}")

            character = self.itos[token_id]
            if character == self.UNK_TOKEN:
                result.append("�")
            else:
                result.append(character)

        return "".join(result)

    def save(self, path):
        """Сохраняет словарь токенизатора в JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "type": "character",
            "itos": self.itos,
        }

        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path):
        """Загружает ранее сохранённый словарь токенизатора."""
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))

        if data.get("type") != "character":
            raise ValueError("Неподдерживаемый тип токенизатора.")

        itos = data.get("itos")
        if not isinstance(itos, list) or not itos or itos[0] != cls.UNK_TOKEN:
            raise ValueError("Файл токенизатора повреждён или имеет неверный формат.")

        tokenizer = cls.__new__(cls)
        tokenizer.itos = itos
        tokenizer.stoi = {
            character: index for index, character in enumerate(itos)
        }
        return tokenizer
