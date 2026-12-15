"""Retrievers: dense, BM25 and hybrid (RRF)."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from app.embeddings.base import Embedder
from app.ingestion.chunkers import Chunk
from app.stores.base import VectorStore

_TOKEN = re.compile(r"[a-z0-9]+")


@dataclass
class Hit:
    chunk: Chunk
    score: float


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class Retriever(ABC):
    @abstractmethod
    def retrieve(self, query: str, k: int, doc_ids: list[str] | None = None) -> list[Hit]: ...


class DenseRetriever(Retriever):
    def __init__(self, store: VectorStore, embedder: Embedder) -> None:
        self.store = store
        self.embedder = embedder

    def retrieve(self, query: str, k: int, doc_ids: list[str] | None = None) -> list[Hit]:
        qv = self.embedder.embed_query(query)
        return [Hit(c, s) for c, s in self.store.search(qv, k, doc_ids)]


class BM25Retriever(Retriever):
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.text) or ["_"] for c in chunks]) if chunks else None

    def retrieve(self, query: str, k: int, doc_ids: list[str] | None = None) -> list[Hit]:
        if not self.bm25:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        out = []
        for i in order:
            c = self.chunks[i]
            if doc_ids and c.doc_id not in doc_ids:
                continue
            out.append(Hit(c, float(scores[i])))
            if len(out) == k:
                break
        return out


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Reciprocal Rank Fusion: score(d) = sum over lists of 1 / (k + rank)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return scores


class HybridRetriever(Retriever):
    def __init__(
        self, dense: DenseRetriever, bm25: BM25Retriever, dense_k: int = 20, bm25_k: int = 20, rrf_k: int = 60
    ) -> None:
        self.dense, self.bm25 = dense, bm25
        self.dense_k, self.bm25_k, self.rrf_k = dense_k, bm25_k, rrf_k

    def retrieve(self, query: str, k: int, doc_ids: list[str] | None = None) -> list[Hit]:
        d = self.dense.retrieve(query, self.dense_k, doc_ids)
        b = self.bm25.retrieve(query, self.bm25_k, doc_ids)
        fused = rrf_fuse([[h.chunk.chunk_id for h in d], [h.chunk.chunk_id for h in b]], self.rrf_k)
        by_id = {h.chunk.chunk_id: h.chunk for h in (*d, *b)}
        ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:k]
        return [Hit(by_id[cid], score) for cid, score in ranked]
