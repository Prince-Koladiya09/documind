"""Hugging Face sentence-transformer adapters: bge, e5, MiniLM, or any local fine-tuned model."""

from __future__ import annotations

import numpy as np

from app.embeddings.base import Embedder, l2_normalize

PRESETS = {
    "bge": {
        "model": "BAAI/bge-small-en-v1.5",
        "query_prefix": "Represent this sentence for searching relevant passages: ",
        "doc_prefix": "",
    },
    "e5": {"model": "intfloat/e5-base-v2", "query_prefix": "query: ", "doc_prefix": "passage: "},
    "minilm": {"model": "sentence-transformers/all-MiniLM-L6-v2", "query_prefix": "", "doc_prefix": ""},
}


class HFEmbedder(Embedder):
    def __init__(self, model: str, query_prefix: str = "", doc_prefix: str = "", batch_size: int = 32) -> None:
        from sentence_transformers import SentenceTransformer  # lazy: heavy import

        self.model_name = model
        self.name = f"hf:{model}"
        self.query_prefix = query_prefix
        self.doc_prefix = doc_prefix
        self.batch_size = batch_size
        self._model = SentenceTransformer(model)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def _embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._model.encode(
            [self.doc_prefix + t for t in texts],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def embed_query(self, text: str) -> np.ndarray:
        v = self._model.encode([self.query_prefix + text], normalize_embeddings=True, show_progress_bar=False)
        return l2_normalize(v)[0]
