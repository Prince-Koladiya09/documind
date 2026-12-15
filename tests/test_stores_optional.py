"""Integration tests for the Chroma and Qdrant adapters (skipped when the packages are not installed)."""

import pytest

from app.embeddings.hashing import HashingEmbedder
from app.ingestion.chunkers import Chunk

TEXTS = ["photosynthesis chlorophyll sunlight", "transformer attention heads", "rank fusion bm25 dense"]
CHUNKS = [Chunk(f"c{i}", f"d{i % 2}", "t.pdf", i + 1, t, "x", 5) for i, t in enumerate(TEXTS)]


def check(store):
    emb = HashingEmbedder()
    store.add(CHUNKS, emb.embed_documents(TEXTS))
    q = emb.embed_query("attention in a transformer")
    assert store.search(q, 2)[0][0].chunk_id == "c1"
    assert {c.doc_id for c, _ in store.search(q, 3, doc_ids=["d0"])} == {"d0"}


def test_qdrant_two_stores_share_local_path(tmp_path):
    pytest.importorskip("qdrant_client")
    from app.stores.qdrant_store import QdrantStore

    a = QdrantStore("docmind_a", 256, path=str(tmp_path / "q"))
    b = QdrantStore("docmind_b", 256, path=str(tmp_path / "q"))  # would raise a lock error without client sharing
    check(a)
    check(b)


def test_chroma(tmp_path):
    pytest.importorskip("chromadb")
    from app.stores.chroma_store import ChromaStore

    check(ChromaStore("docmind_test", path=str(tmp_path / "c")))
