"""Pluggable text embeddings.

The default :class:`HashingEmbedder` is dependency-free and deterministic so the
MVP and its tests run fully offline. It hashes word n-grams into a fixed-width
vector (the "hashing trick") and L2-normalizes, which gives a serviceable
lexical-overlap cosine similarity — enough to demonstrate temporal retrieval.

Swap in :class:`SentenceTransformerEmbedder` (or any object with an
``embed(list[str]) -> list[list[float]]`` method) for semantic-quality vectors.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

_WORD_RE = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def _tokens(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


class HashingEmbedder:
    """Deterministic, offline bag-of-words hashing embedder."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        toks = _tokens(text)
        # unigrams + bigrams for a little word-order signal
        grams = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        for g in grams:
            h = int(hashlib.md5(g.encode()).hexdigest(), 16)
            idx = h % self.dim
            sign = 1.0 if (h >> 8) & 1 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            return vec
        return [v / norm for v in vec]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]


class SentenceTransformerEmbedder:
    """Optional semantic embedder. Requires ``sentence-transformers``."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer  # type: ignore

        self._model = SentenceTransformer(model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed(self, texts: list[str]) -> list[list[float]]:
        vecs = self._model.encode(texts, normalize_embeddings=True)
        return [list(map(float, v)) for v in vecs]


def default_embedder() -> Embedder:
    return HashingEmbedder()
