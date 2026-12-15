from __future__ import annotations

import faiss
import numpy as np

from app.ingestion.chunkers import Chunk
from app.stores.base import VectorStore


class FaissStore(VectorStore):
    name = "faiss"

    def __init__(self, dim: int) -> None:
        self.index = faiss.IndexFlatIP(dim)  # exact search; vectors are L2-normalised
        self.chunks: list[Chunk] = []

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) == 0:
            return
        self.index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        self.chunks.extend(chunks)

    def search(self, vector: np.ndarray, k: int, doc_ids: list[str] | None = None) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        fetch = len(self.chunks) if doc_ids else min(k, len(self.chunks))
        scores, idx = self.index.search(np.ascontiguousarray(vector.reshape(1, -1), dtype=np.float32), fetch)
        out = []
        for s, i in zip(scores[0], idx[0]):
            if i < 0:
                continue
            c = self.chunks[i]
            if doc_ids and c.doc_id not in doc_ids:
                continue
            out.append((c, float(s)))
            if len(out) == k:
                break
        return out
