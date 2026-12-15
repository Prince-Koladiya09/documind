from __future__ import annotations

from app.core.config import Settings
from app.stores.base import VectorStore


def build_store(kind: str, dim: int, collection: str, settings: Settings) -> VectorStore:
    if kind == "faiss":
        from app.stores.faiss_store import FaissStore

        return FaissStore(dim)
    if kind == "chroma":
        from app.stores.chroma_store import ChromaStore

        return ChromaStore(collection, path=str(settings.data_dir / "chroma"))
    if kind == "qdrant":
        from app.stores.qdrant_store import QdrantStore

        return QdrantStore(collection, dim, url=settings.qdrant_url, path=str(settings.data_dir / "qdrant"))
    raise ValueError(f"Unknown vector store: {kind}")
