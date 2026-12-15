"""Cross-encoder re-ranking (FR-14)."""

from __future__ import annotations

from app.retrieval.base import Hit


class CrossEncoderReranker:
    def __init__(self, model: str = "BAAI/bge-reranker-base") -> None:
        from sentence_transformers import CrossEncoder  # lazy: heavy import

        self.model_name = model
        self._model = CrossEncoder(model)

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        if not hits:
            return []
        scores = self._model.predict([(query, h.chunk.text) for h in hits], show_progress_bar=False)
        ranked = sorted(zip(hits, scores), key=lambda p: float(p[1]), reverse=True)
        return [Hit(h.chunk, float(s)) for h, s in ranked]
