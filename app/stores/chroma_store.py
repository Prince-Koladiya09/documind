from __future__ import annotations

import numpy as np

from app.ingestion.chunkers import Chunk
from app.stores.base import VectorStore


class ChromaStore(VectorStore):
    name = "chroma"

    def __init__(self, collection: str, path: str | None = None) -> None:
        import chromadb

        client = chromadb.PersistentClient(path=path) if path else chromadb.EphemeralClient()
        try:
            client.delete_collection(collection)
        except Exception:  # noqa: BLE001, S110 - collection may not exist yet
            pass
        self.col = client.create_collection(collection, metadata={"hnsw:space": "cosine"})
        self._chunks: dict[str, Chunk] = {}

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        for i in range(0, len(chunks), 500):
            part = chunks[i : i + 500]
            self.col.add(
                ids=[c.chunk_id for c in part],
                embeddings=vectors[i : i + 500].tolist(),
                documents=[c.text for c in part],
                metadatas=[
                    {
                        "doc_id": c.doc_id,
                        "title": c.title,
                        "page": c.page,
                        "strategy": c.strategy,
                        "token_count": c.token_count,
                    }
                    for c in part
                ],
            )
        self._chunks.update({c.chunk_id: c for c in chunks})

    def search(self, vector: np.ndarray, k: int, doc_ids: list[str] | None = None) -> list[tuple[Chunk, float]]:
        where = {"doc_id": {"$in": doc_ids}} if doc_ids else None
        res = self.col.query(query_embeddings=[vector.tolist()], n_results=k, where=where)
        ids, dists = res["ids"][0], res["distances"][0]
        return [(self._chunks[i], 1.0 - float(d)) for i, d in zip(ids, dists)]  # cosine distance -> similarity
