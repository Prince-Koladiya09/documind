"""Pluggable embedder interface (FR-7) with an on-disk cache (FR-5)."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from app.core.cache import SqliteCache, sha256


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.clip(norms, 1e-12, None)


class Embedder(ABC):
    """All embedders return L2-normalised float32 arrays, so inner product == cosine."""

    name: str
    dim: int

    @abstractmethod
    def _embed_documents(self, texts: list[str]) -> np.ndarray: ...

    @abstractmethod
    def embed_query(self, text: str) -> np.ndarray: ...

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, getattr(self, "dim", 0)), dtype=np.float32)
        return l2_normalize(self._embed_documents(texts))


class CachedEmbedder(Embedder):
    """Wraps an embedder with a disk cache keyed by sha256(model, text)."""

    def __init__(self, inner: Embedder, cache: SqliteCache) -> None:
        self.inner = inner
        self.cache = cache
        self.name = inner.name
        self.hits = 0
        self.misses = 0

    @property
    def dim(self) -> int:  # type: ignore[override]
        return self.inner.dim

    def _key(self, text: str) -> str:
        return sha256(self.inner.name, str(getattr(self.inner, "dim", "")), text)

    def _embed_documents(self, texts: list[str]) -> np.ndarray:
        keys = [self._key(t) for t in texts]
        cached = self.cache.get_many(list(set(keys)))
        missing = sorted({i for i, k in enumerate(keys) if k not in cached}, key=lambda i: i)
        # de-duplicate missing texts
        uniq: dict[str, int] = {}
        for i in missing:
            uniq.setdefault(keys[i], i)
        if uniq:
            new_vecs = self.inner.embed_documents([texts[i] for i in uniq.values()])
            to_store = {}
            for (k, _), v in zip(uniq.items(), new_vecs):
                arr = np.asarray(v, dtype=np.float32)
                cached[k] = arr.tobytes()
                to_store[k] = cached[k]
            self.cache.set_many(to_store)
        self.misses += len(uniq)
        self.hits += len(texts) - len(uniq)
        return np.stack([np.frombuffer(cached[k], dtype=np.float32) for k in keys])

    def embed_query(self, text: str) -> np.ndarray:
        return self.inner.embed_query(text)
