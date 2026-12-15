"""Deterministic, offline hashing embedder (bag of words). Used for tests, CI and API-key-free demos."""

from __future__ import annotations

import hashlib
import re

import numpy as np

from app.embeddings.base import Embedder, l2_normalize

_TOKEN = re.compile(r"[a-z0-9]+")


class HashingEmbedder(Embedder):
    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in _TOKEN.findall(text.lower()):
            h = int.from_bytes(hashlib.md5(tok.encode()).digest()[:4], "little")  # noqa: S324
            v[h % self.dim] += 1.0
        return v

    def _embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return l2_normalize(self._vec(text))
