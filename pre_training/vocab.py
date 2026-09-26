"""Vocabulary loading helpers for TLS token ids."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VOCAB_DIR = PROJECT_ROOT / "vocabs"

RECORD_LENGTH_VOCAB_PATH = VOCAB_DIR / "record_length_vocab.txt"
RECORD_DIRECTION_VOCAB_PATH = VOCAB_DIR / "record_direction_vocab.txt"
HANDSHAKE_BYTE_VOCAB_PATH = VOCAB_DIR / "handshake_byte_vocab.txt"


def load_vocab(path: Path) -> List[str]:
    if not path.exists():
        raise FileNotFoundError(f"vocab file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        tokens = [line.rstrip("\n") for line in handle]
    if not tokens:
        raise ValueError(f"vocab file is empty: {path}")
    return tokens


def token_to_id(vocab: Iterable[str]) -> Dict[str, int]:
    mapping: Dict[str, int] = {}
    for idx, token in enumerate(vocab):
        if token in mapping:
            raise ValueError(f"duplicate token in vocab: {token}")
        mapping[token] = idx
    return mapping


def numeric_token_ids(vocab: Iterable[str]) -> List[int]:
    ids = []
    for token in vocab:
        if token.isdecimal():
            ids.append(int(token))
    return ids
