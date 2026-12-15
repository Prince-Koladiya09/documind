import numpy as np

from app.embeddings.hashing import HashingEmbedder
from app.ingestion.chunkers import Chunk
from app.retrieval.base import BM25Retriever, DenseRetriever, HybridRetriever, rrf_fuse
from app.stores.faiss_store import FaissStore


def mk(i, text, doc="d1", page=1):
    return Chunk(f"c{i}", doc, f"{doc}.pdf", page, text, "test", 10)


CHUNKS = [
    mk(0, "photosynthesis chlorophyll sunlight glucose"),
    mk(1, "transformer attention heads positional encoding"),
    mk(2, "reciprocal rank fusion hybrid bm25 dense retrieval", doc="d2"),
]


def build():
    emb = HashingEmbedder()
    store = FaissStore(emb.dim)
    store.add(CHUNKS, emb.embed_documents([c.text for c in CHUNKS]))
    return DenseRetriever(store, emb), BM25Retriever(CHUNKS)


def test_rrf_fuse_prefers_items_ranked_high_in_both():
    s = rrf_fuse([["a", "b", "c"], ["b", "a", "d"]], k=60)
    assert s["a"] == s["b"] and s["a"] > s["c"] and s["a"] > s["d"]
    assert s["b"] == 1 / 62 + 1 / 61


def test_dense_retrieval_finds_relevant_chunk():
    dense, _ = build()
    assert dense.retrieve("how does attention work in a transformer", 2)[0].chunk.chunk_id == "c1"


def test_bm25_retrieval():
    _, bm25 = build()
    assert bm25.retrieve("chlorophyll sunlight", 1)[0].chunk.chunk_id == "c0"


def test_hybrid_returns_fused_ranking():
    dense, bm25 = build()
    hits = HybridRetriever(dense, bm25, 3, 3).retrieve("reciprocal rank fusion", 2)
    assert hits[0].chunk.chunk_id == "c2" and len(hits) == 2


def test_doc_filter_in_all_retrievers():
    dense, bm25 = build()
    hybrid = HybridRetriever(dense, bm25)
    for r in (dense, bm25, hybrid):
        hits = r.retrieve("attention fusion photosynthesis", 5, doc_ids=["d2"])
        assert hits and all(h.chunk.doc_id == "d2" for h in hits)


def test_faiss_empty_and_scores_sorted():
    assert FaissStore(8).search(np.ones(8, dtype=np.float32), 3) == []
    dense, _ = build()
    scores = [h.score for h in dense.retrieve("attention", 3)]
    assert scores == sorted(scores, reverse=True)
