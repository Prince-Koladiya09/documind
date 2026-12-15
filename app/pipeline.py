"""RAG pipeline orchestration: ingest -> (lazy) index per config -> retrieve -> generate.

Everything is swappable through ``PipelineConfig``; indexes are built lazily per
(chunker, embedder, store, document-set) and memoised, with embeddings cached on disk.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from app.core.config import PipelineConfig, Settings, get_settings
from app.core.cost import CostTracker
from app.core.db import QueryLog
from app.core.logging import get_logger, stage_timer
from app.embeddings.base import Embedder
from app.embeddings.factory import build_embedder
from app.ingestion.chunkers import Chunk, make_chunker
from app.ingestion.parsers import parse_pdf
from app.llm.base import LLMClient
from app.llm.factory import build_llm
from app.prompts.templates import RAG_SYSTEM, build_long_context_prompt, build_rag_prompt
from app.retrieval.base import BM25Retriever, DenseRetriever, Hit, HybridRetriever, Retriever
from app.stores.factory import build_store

log = get_logger(__name__)

CITATION_RE = re.compile(r"\[([^\[\]]+?),\s*p\.?\s*(\d+)\]")
MIN_POOL = 10  # always rank at least this many so Recall@k / nDCG@k can be computed for k <= 10


# ------------------------------------------------------------------ schemas
@dataclass
class Document:
    doc_id: str
    title: str
    path: str
    num_pages: int
    uploaded_at: str


class Citation(BaseModel):
    doc: str
    page: int
    chunk_id: str | None = None


class SourceChunk(BaseModel):
    chunk_id: str
    doc: str
    page: int
    text: str
    score: float


class Usage(BaseModel):
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0


class QueryResult(BaseModel):
    query_id: str | None = None
    config_id: str
    question: str
    answer: str
    citations: list[Citation]
    sources: list[SourceChunk]
    timings_ms: dict[str, float]
    usage: Usage


@dataclass
class RetrievalResult:
    ranked: list[Hit]  # full ranked list (after re-ranking), length >= top_k when available
    context: list[Hit]  # what is actually sent to the LLM
    candidates: list[Hit]  # pre-rerank pool (for failure analysis)
    timings: dict[str, float] = field(default_factory=dict)


@dataclass
class Index:
    chunks: list[Chunk]
    embedder: Embedder
    retriever: Retriever


# ------------------------------------------------------------------ registry
class DocumentRegistry:
    def __init__(self, data_dir: Path) -> None:
        self.file = data_dir / "documents.json"
        self.parsed_dir = data_dir / "parsed"
        self.parsed_dir.mkdir(parents=True, exist_ok=True)

    def list(self) -> list[Document]:
        if not self.file.exists():
            return []
        return [Document(**d) for d in json.loads(self.file.read_text())]

    def _save(self, docs: list[Document]) -> None:
        self.file.write_text(json.dumps([asdict(d) for d in docs], indent=2))

    def add(self, doc: Document, pages: list[tuple[int, str]]) -> None:
        docs = [d for d in self.list() if d.doc_id != doc.doc_id] + [doc]
        self._save(docs)
        (self.parsed_dir / f"{doc.doc_id}.json").write_text(json.dumps(pages))

    def pages(self, doc_id: str) -> list[tuple[int, str]]:
        return [tuple(p) for p in json.loads((self.parsed_dir / f"{doc_id}.json").read_text())]  # type: ignore[misc]


# ------------------------------------------------------------------ pipeline
class RAGPipeline:
    def __init__(
        self, settings: Settings | None = None, tracker: CostTracker | None = None, log_queries: bool = True
    ) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_dirs()
        self.registry = DocumentRegistry(self.settings.data_dir)
        self.tracker = tracker
        self.querylog = QueryLog(self.settings.data_dir / "docmind.sqlite") if log_queries else None
        self._embedders: dict[str, Embedder] = {}
        self._indexes: dict[str, Index] = {}
        self._llms: dict[str, LLMClient] = {}
        self._rerankers: dict[str, object] = {}

    # ---- ingestion
    def ingest_pdf(self, path: str | Path, title: str | None = None) -> Document:
        path = Path(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:10]
        doc_id = f"d{digest}"
        dest = self.settings.data_dir / "pdfs" / f"{doc_id}_{path.name}"
        if path.resolve() != dest.resolve():
            shutil.copy(path, dest)
        with stage_timer(log, "parse", file=path.name):
            pages = parse_pdf(dest)
        doc = Document(doc_id, title or path.name, str(dest), len(pages), datetime.now(UTC).isoformat())
        self.registry.add(doc, pages)
        self._indexes.clear()  # document set changed -> indexes rebuild lazily (embeddings are cached)
        return doc

    def documents(self) -> list[Document]:
        return self.registry.list()

    # ---- components
    def embedder_for(self, cfg: PipelineConfig) -> Embedder:
        key = f"{cfg.embedder}|{cfg.embedding_dim}"
        if key not in self._embedders:
            self._embedders[key] = build_embedder(cfg.embedder, cfg.embedding_dim, self.settings)
        return self._embedders[key]

    def llm_for(self, cfg: PipelineConfig) -> LLMClient:
        key = f"{cfg.llm.provider}|{cfg.llm.tier}|{cfg.llm.model}"
        if key not in self._llms:
            self._llms[key] = build_llm(cfg.llm, self.settings, self.tracker)
        return self._llms[key]

    def reranker_for(self, cfg: PipelineConfig):
        assert cfg.reranker
        if cfg.reranker.model not in self._rerankers:
            from app.retrieval.reranker import CrossEncoderReranker

            self._rerankers[cfg.reranker.model] = CrossEncoderReranker(cfg.reranker.model)
        return self._rerankers[cfg.reranker.model]

    # ---- indexing
    def _index_key(self, cfg: PipelineConfig, docs: list[Document]) -> str:
        blob = json.dumps(
            [cfg.chunker.model_dump(), cfg.embedder, cfg.embedding_dim, cfg.store, sorted(d.doc_id for d in docs)],
            sort_keys=True,
        )
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def get_index(self, cfg: PipelineConfig) -> Index:
        docs = self.documents()
        if not docs:
            raise ValueError("No documents ingested yet. Upload a PDF first.")
        key = self._index_key(cfg, docs)
        if key in self._indexes:
            return self._indexes[key]
        embedder = self.embedder_for(cfg)
        chunker = make_chunker(cfg.chunker, embedder)
        with stage_timer(log, "chunk", strategy=cfg.chunker.type):
            chunks: list[Chunk] = []
            for d in docs:
                chunks += chunker.chunk_pages(d.doc_id, d.title, self.registry.pages(d.doc_id))
        with stage_timer(log, "index", n_chunks=len(chunks), embedder=cfg.embedder, store=cfg.store):
            vectors = embedder.embed_documents([c.text for c in chunks])
            store = build_store(cfg.store, vectors.shape[1], f"docmind_{key}", self.settings)
            store.add(chunks, vectors)
        dense = DenseRetriever(store, embedder)
        r = cfg.retriever
        if r.type == "dense":
            retriever: Retriever = dense
        elif r.type == "bm25":
            retriever = BM25Retriever(chunks)
        else:
            retriever = HybridRetriever(dense, BM25Retriever(chunks), r.dense_k, r.bm25_k)
        idx = Index(chunks, embedder, retriever)
        self._indexes[key] = idx
        return idx

    # ---- retrieval
    def retrieve(self, question: str, cfg: PipelineConfig, doc_ids: list[str] | None = None) -> RetrievalResult:
        timings: dict[str, float] = {}
        with stage_timer(log, "index_lookup", timings):
            idx = self.get_index(cfg)
        pool_k = max(cfg.top_k, MIN_POOL, cfg.retriever.dense_k if cfg.reranker else 0)
        with stage_timer(log, "retrieve", timings):
            candidates = idx.retriever.retrieve(question, pool_k, doc_ids)
        ranked = candidates
        if cfg.reranker:
            with stage_timer(log, "rerank", timings):
                ranked = self.reranker_for(cfg).rerank(question, candidates)
        n = cfg.reranker.top_n if cfg.reranker else cfg.top_k
        return RetrievalResult(ranked=ranked, context=ranked[:n], candidates=candidates, timings=timings)

    # ---- generation
    def _long_context_pages(self, doc_ids: list[str] | None) -> list[tuple[str, int, str]]:
        pages = []
        for d in self.documents():
            if doc_ids and d.doc_id not in doc_ids:
                continue
            pages += [(d.title, p, t) for p, t in self.registry.pages(d.doc_id)]
        return pages

    @staticmethod
    def parse_citations(answer: str, hits: list[Hit]) -> list[Citation]:
        out: list[Citation] = []
        seen: set[tuple[str, int]] = set()
        for doc, page in CITATION_RE.findall(answer):
            doc, page = doc.strip(), int(page)
            if (doc, page) in seen:
                continue
            seen.add((doc, page))
            match = next((h.chunk for h in hits if h.chunk.title == doc and h.chunk.page == page), None)
            out.append(Citation(doc=doc, page=page, chunk_id=match.chunk_id if match else None))
        return out

    def _prepare(self, question: str, cfg: PipelineConfig, doc_ids: list[str] | None):
        timings: dict[str, float] = {}
        if cfg.mode == "long_context":
            return None, build_long_context_prompt(question, self._long_context_pages(doc_ids)), timings
        rr = self.retrieve(question, cfg, doc_ids)
        timings.update(rr.timings)
        return rr, build_rag_prompt(question, [h.chunk for h in rr.context]), timings

    def query(self, question: str, cfg: PipelineConfig, doc_ids: list[str] | None = None) -> QueryResult:
        return self.query_with_retrieval(question, cfg, doc_ids)[0]

    def query_with_retrieval(
        self, question: str, cfg: PipelineConfig, doc_ids: list[str] | None = None
    ) -> tuple[QueryResult, RetrievalResult | None]:
        """Like ``query`` but also returns the full retrieval result (used by the benchmark harness)."""
        start = time.perf_counter()
        rr, prompt, timings = self._prepare(question, cfg, doc_ids)
        llm = self.llm_for(cfg)
        with stage_timer(log, "generate", timings, model=llm.model):
            resp = llm.generate(prompt, system=RAG_SYSTEM, temperature=cfg.llm.temperature)
        total_ms = (time.perf_counter() - start) * 1000
        timings["total"] = round(total_ms, 2)
        hits = rr.context if rr else []
        result = QueryResult(
            config_id=cfg.config_id,
            question=question,
            answer=resp.text,
            citations=self.parse_citations(resp.text, hits),
            sources=[
                SourceChunk(
                    chunk_id=h.chunk.chunk_id, doc=h.chunk.title, page=h.chunk.page, text=h.chunk.text, score=h.score
                )
                for h in hits
            ],
            timings_ms=timings,
            usage=Usage(tokens_in=resp.tokens_in, tokens_out=resp.tokens_out, cost_usd=resp.cost_usd),
        )
        if self.querylog:
            result.query_id = self.querylog.log(
                question=question,
                config_id=cfg.config_id,
                retrieved_ids=[h.chunk.chunk_id for h in hits],
                answer=resp.text,
                latency_ms=total_ms,
                tokens_in=resp.tokens_in,
                tokens_out=resp.tokens_out,
                cost_usd=resp.cost_usd,
            )
        return result, rr

    def stream_query(self, question: str, cfg: PipelineConfig, doc_ids: list[str] | None = None) -> Iterator[dict]:
        """Yield ``{"token": str}`` events, then a final ``{"done": True, "result": QueryResult-dict}``.

        If the model connection breaks mid-answer (e.g. a 503), a ``{"reset": True}`` event is sent so the
        client clears the partial text, and the answer is regenerated (up to 3 attempts).
        """
        from app.embeddings.gemini import is_retryable

        start = time.perf_counter()
        rr, prompt, timings = self._prepare(question, cfg, doc_ids)
        llm = self.llm_for(cfg)
        parts: list[str] = []
        gen_start = time.perf_counter()
        attempts = 3
        for attempt in range(attempts):
            try:
                for tok in llm.stream(prompt, system=RAG_SYSTEM, temperature=cfg.llm.temperature):
                    parts.append(tok)
                    yield {"token": tok}
                break
            except Exception as exc:  # noqa: BLE001
                if not is_retryable(exc) or attempt == attempts - 1:
                    raise
                log.warning(
                    "stream interrupted, retrying",
                    extra={"fields": {"attempt": attempt + 1, "error": str(exc)}},
                )
                parts.clear()
                yield {"reset": True}
                time.sleep(2 * (attempt + 1))
        timings["generate"] = round((time.perf_counter() - gen_start) * 1000, 2)
        timings["total"] = round((time.perf_counter() - start) * 1000, 2)
        answer = "".join(parts)
        hits = rr.context if rr else []
        tin, tout = llm.count_tokens(prompt), llm.count_tokens(answer)
        from app.core.cost import estimate_cost

        result = QueryResult(
            config_id=cfg.config_id,
            question=question,
            answer=answer,
            citations=self.parse_citations(answer, hits),
            sources=[
                SourceChunk(
                    chunk_id=h.chunk.chunk_id, doc=h.chunk.title, page=h.chunk.page, text=h.chunk.text, score=h.score
                )
                for h in hits
            ],
            timings_ms=timings,
            usage=Usage(tokens_in=tin, tokens_out=tout, cost_usd=estimate_cost(llm.model, tin, tout)),
        )
        yield {"done": True, "result": result.model_dump()}
