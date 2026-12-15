from __future__ import annotations

import uuid

import numpy as np

from app.ingestion.chunkers import Chunk
from app.stores.base import VectorStore

_CLIENTS: dict[tuple, object] = {}  # local-path mode locks the folder, so share one client per location


class QdrantStore(VectorStore):
    name = "qdrant"

    def __init__(self, collection: str, dim: int, url: str | None = None, path: str | None = None) -> None:
        from qdrant_client import QdrantClient, models

        self._models = models
        key = (url, path)
        if key not in _CLIENTS:
            if url:
                _CLIENTS[key] = QdrantClient(url=url)
            elif path:
                _CLIENTS[key] = QdrantClient(path=path)
            else:
                _CLIENTS[key] = QdrantClient(":memory:")
        self.client = _CLIENTS[key]
        self.collection = collection
        if self.client.collection_exists(collection):
            self.client.delete_collection(collection)
        self.client.create_collection(
            collection, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE)
        )
        self._chunks: dict[str, Chunk] = {}

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        m = self._models
        for i in range(0, len(chunks), 256):
            part = chunks[i : i + 256]
            points = [
                m.PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, c.chunk_id)),
                    vector=vectors[i + j].tolist(),
                    payload={"chunk_id": c.chunk_id, "doc_id": c.doc_id, "page": c.page},
                )
                for j, c in enumerate(part)
            ]
            self.client.upsert(self.collection, points=points)
        self._chunks.update({c.chunk_id: c for c in chunks})

    def search(self, vector: np.ndarray, k: int, doc_ids: list[str] | None = None) -> list[tuple[Chunk, float]]:
        m = self._models
        flt = m.Filter(must=[m.FieldCondition(key="doc_id", match=m.MatchAny(any=doc_ids))]) if doc_ids else None
        res = self.client.query_points(self.collection, query=vector.tolist(), limit=k, query_filter=flt)
        return [(self._chunks[p.payload["chunk_id"]], float(p.score)) for p in res.points]
