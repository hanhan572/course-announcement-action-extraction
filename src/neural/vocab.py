"""Vocabulary construction and pretrained GloVe embedding matrices."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from src.data.records import tokenize

PAD, UNK = '<pad>', '<unk>'


def norm_token(token: str, lowercase: bool = True) -> str:
    """Lowercase (GloVe 6B is uncased) and unify the curly apostrophe."""
    token = token.replace('’', "'")
    return token.lower() if lowercase else token


class Vocabulary:
    def __init__(self, tokens: list[str]):
        self.itos = [PAD, UNK, *tokens]
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}

    pad_id, unk_id = 0, 1

    def __len__(self):
        return len(self.itos)

    def encode(self, tokens: list[str]) -> list[int]:
        return [self.stoi.get(t, self.unk_id) for t in tokens]

    def save(self, path: Path, meta: dict | None = None):
        path.write_text(json.dumps({'itos': self.itos, 'meta': meta or {}}, ensure_ascii=False) + '\n',
                        encoding='utf-8')

    @classmethod
    def load(cls, path: Path) -> 'Vocabulary':
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        vocab = cls([])
        vocab.itos = data['itos']
        vocab.stoi = {tok: i for i, tok in enumerate(vocab.itos)}
        return vocab


def training_token_counts(records: list[dict], lowercase: bool = True) -> Counter:
    return Counter(norm_token(tok, lowercase) for row in records for tok, _, _ in tokenize(row['text']))


def read_glove(path: Path, dim: int, limit: int | None = None) -> dict[str, np.ndarray]:
    """Read a GloVe text file. Lines are ordered by corpus frequency, so `limit` keeps the top-N."""
    vectors = {}
    with open(path, encoding='utf-8') as f:
        for i, line in enumerate(f):
            parts = line.rstrip().split(' ')
            if len(parts) != dim + 1:
                continue
            vectors[parts[0]] = np.asarray(parts[1:], dtype=np.float32)
            if limit is not None and len(vectors) >= limit:
                break
    return vectors


def build_vocabulary(train_records: list[dict], glove: dict[str, np.ndarray] | None, glove_top: list[str],
                     lowercase: bool = True) -> tuple[Vocabulary, dict]:
    """Training tokens (any frequency) followed by the top-N GloVe words not seen in training.

    Only the training split and the GloVe word list are consulted; no validation/test text.
    """
    counts = training_token_counts(train_records, lowercase)
    train_tokens = sorted(counts, key=lambda t: (-counts[t], t))
    seen = set(train_tokens)
    extra = [w for w in glove_top if w not in seen]
    vocab = Vocabulary(train_tokens + extra)
    covered_types = sum(1 for t in train_tokens if glove is not None and t in glove)
    covered_tokens = sum(c for t, c in counts.items() if glove is not None and t in glove)
    stats = {
        'training_token_types': len(train_tokens),
        'training_token_count': int(sum(counts.values())),
        'glove_extension_types': len(extra),
        'vocabulary_size_including_pad_unk': len(vocab),
        'training_type_coverage': covered_types / len(train_tokens) if train_tokens else 0.0,
        'training_token_coverage': covered_tokens / sum(counts.values()) if counts else 0.0,
        'training_types_without_glove': [t for t in train_tokens if glove is None or t not in glove][:50],
    }
    return vocab, stats


def embedding_matrix(vocab: Vocabulary, glove: dict[str, np.ndarray] | None, dim: int, seed: int,
                     unk_std: float) -> tuple[np.ndarray, int]:
    """GloVe rows where available; seeded N(0, unk_std) otherwise; zero vector for PAD."""
    rng = np.random.default_rng(seed)
    matrix = rng.normal(0.0, unk_std, size=(len(vocab), dim)).astype(np.float32)
    matrix[vocab.pad_id] = 0.0
    hits = 0
    if glove is not None:
        for i, tok in enumerate(vocab.itos):
            if tok in glove:
                matrix[i] = glove[tok]
                hits += 1
    return matrix, hits


def coverage(records: list[dict], vocab: Vocabulary, lowercase: bool = True) -> dict:
    """Token-level vocabulary coverage of an arbitrary split (diagnostic only, never used for fitting)."""
    toks = [norm_token(t, lowercase) for row in records for t, _, _ in tokenize(row['text'])]
    known = sum(1 for t in toks if t in vocab.stoi)
    return {'tokens': len(toks), 'known_tokens': known, 'oov_rate': 1 - known / len(toks) if toks else 0.0}
