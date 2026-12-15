"""Chunking strategies: fixed-size, recursive and semantic.

Sizes are expressed in *estimated tokens* (characters / 4) so configs stay model-agnostic.
Chunks never cross page boundaries, which keeps page-level citations exact.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import numpy as np

from app.core.config import ChunkerCfg

if TYPE_CHECKING:
    from app.embeddings.base import Embedder

CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    page: int
    text: str
    strategy: str
    token_count: int

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Chunk:
        return cls(**d)


class Chunker(ABC):
    strategy: str

    @abstractmethod
    def split_text(self, text: str) -> list[str]: ...

    def chunk_pages(self, doc_id: str, title: str, pages: list[tuple[int, str]]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for page, text in pages:
            if not text.strip():
                continue
            for i, piece in enumerate(self.split_text(text)):
                piece = piece.strip()
                if not piece:
                    continue
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc_id}-p{page}-{i:03d}",
                        doc_id=doc_id,
                        title=title,
                        page=page,
                        text=piece,
                        strategy=self.strategy,
                        token_count=estimate_tokens(piece),
                    )
                )
        return chunks


class FixedChunker(Chunker):
    strategy = "fixed"

    def __init__(self, size: int = 800, overlap: int = 100) -> None:
        self.window = max(1, size * CHARS_PER_TOKEN)
        self.step = max(1, self.window - max(0, overlap) * CHARS_PER_TOKEN)

    def split_text(self, text: str) -> list[str]:
        if len(text) <= self.window:
            return [text]
        out = []
        for start in range(0, len(text), self.step):
            out.append(text[start : start + self.window])
            if start + self.window >= len(text):
                break
        return out


class RecursiveChunker(Chunker):
    strategy = "recursive"
    SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

    def __init__(self, size: int = 800, overlap: int = 100) -> None:
        self.size = max(1, size * CHARS_PER_TOKEN)
        self.overlap = max(0, overlap * CHARS_PER_TOKEN)

    def _pieces(self, text: str, seps: list[str]) -> list[str]:
        if len(text) <= self.size:
            return [text]
        for i, sep in enumerate(seps):
            if sep == "":
                return [text[j : j + self.size] for j in range(0, len(text), self.size)]
            if sep in text:
                out: list[str] = []
                for part in text.split(sep):
                    if part.strip():
                        out.extend(self._pieces(part, seps[i + 1 :]))
                return out
        return [text]

    def _merge(self, pieces: list[str]) -> list[str]:
        chunks: list[str] = []
        cur = ""
        for p in pieces:
            if cur and len(cur) + 1 + len(p) > self.size:
                chunks.append(cur)
                tail = cur[-self.overlap :] if self.overlap else ""
                if " " in tail:
                    tail = tail[tail.find(" ") + 1 :]  # start overlap on a word boundary
                cur = f"{tail} {p}".strip() if tail else p
            else:
                cur = f"{cur} {p}".strip() if cur else p
        if cur:
            chunks.append(cur)
        return chunks

    def split_text(self, text: str) -> list[str]:
        return self._merge(self._pieces(text, self.SEPARATORS))


_SENT = re.compile(r"(?<=[.!?])\s+")


class SemanticChunker(Chunker):
    """Split where embedding similarity between adjacent sentences drops sharply."""

    strategy = "semantic"

    def __init__(self, embedder: Embedder, size: int = 800, breakpoint_percentile: float = 85.0) -> None:
        self.embedder = embedder
        self.max_chars = max(1, size * CHARS_PER_TOKEN)
        self.percentile = breakpoint_percentile
        self._fallback = RecursiveChunker(size=size, overlap=0)

    def split_text(self, text: str) -> list[str]:
        sentences = [s.strip() for s in _SENT.split(text) if s.strip()]
        if len(sentences) < 4:
            return self._fallback.split_text(text)
        vecs = self.embedder.embed_documents(sentences)
        sims = np.sum(vecs[:-1] * vecs[1:], axis=1)  # vectors are L2-normalised
        dist = 1.0 - sims
        threshold = np.percentile(dist, self.percentile)
        groups: list[list[str]] = [[sentences[0]]]
        for sent, d in zip(sentences[1:], dist):
            if d > threshold:
                groups.append([sent])
            else:
                groups[-1].append(sent)
        out: list[str] = []
        for g in groups:
            joined = " ".join(g)
            out.extend(self._fallback.split_text(joined) if len(joined) > self.max_chars else [joined])
        return out


def make_chunker(cfg: ChunkerCfg, embedder: Embedder | None = None) -> Chunker:
    if cfg.type == "fixed":
        return FixedChunker(cfg.size, cfg.overlap)
    if cfg.type == "recursive":
        return RecursiveChunker(cfg.size, cfg.overlap)
    if cfg.type == "semantic":
        if embedder is None:
            raise ValueError("Semantic chunking requires an embedder")
        return SemanticChunker(embedder, cfg.size)
    raise ValueError(f"Unknown chunker type: {cfg.type}")
