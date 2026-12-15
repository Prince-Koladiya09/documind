"""Build embedders from the string in a config (``gemini``, ``bge``, ``e5``, ``minilm``, ``hashing``, ``hf:<path>``)."""

from __future__ import annotations

from app.core.cache import SqliteCache
from app.core.config import Settings
from app.embeddings.base import CachedEmbedder, Embedder
from app.embeddings.hashing import HashingEmbedder


def build_embedder(name: str, dim: int | None, settings: Settings, use_cache: bool = True) -> Embedder:
    key = name.lower()
    if key == "hashing":
        return HashingEmbedder(dim or 256)  # cheap and deterministic: no cache needed
    if key.startswith("gemini"):
        from app.embeddings.gemini import GeminiEmbedder

        model = name.split(":", 1)[1] if ":" in name else (name if name != "gemini" else None)
        inner: Embedder = GeminiEmbedder(model=model, dim=dim, settings=settings)
    elif key in ("bge", "e5", "minilm"):
        from app.embeddings.hf import PRESETS, HFEmbedder

        p = PRESETS[key]
        inner = HFEmbedder(p["model"], p["query_prefix"], p["doc_prefix"])
    elif key.startswith("hf:"):
        from app.embeddings.hf import HFEmbedder

        inner = HFEmbedder(name[3:])
    else:
        raise ValueError(f"Unknown embedder: {name}")
    if not use_cache:
        return inner
    return CachedEmbedder(inner, SqliteCache(settings.data_dir / "embedding_cache.sqlite"))
