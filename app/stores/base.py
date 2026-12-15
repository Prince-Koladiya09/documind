"""Vector store interface and adapters (FAISS, Chroma, Qdrant)."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from app.ingestion.chunkers import Chunk


class VectorStore(ABC):
    name: str

    @abstractmethod
    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None: ...

    @abstractmethod
    def search(self, vector: np.ndarray, k: int, doc_ids: list[str] | None = None) -> list[tuple[Chunk, float]]:
        """Return up to k ``(chunk, cosine_score)`` pairs, best first, optionally filtered by doc id (FR-15)."""
