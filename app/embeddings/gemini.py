"""Gemini embedding adapter (gemini-embedding-001) with correct task types, batching and retries."""

from __future__ import annotations

import numpy as np
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from app.core.config import Settings, get_settings
from app.embeddings.base import Embedder, l2_normalize

BATCH_SIZE = 100
DEFAULT_DIM = 3072


def is_retryable(exc: BaseException) -> bool:
    """Retry on 429 and 5xx (FR-6)."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    return isinstance(code, int) and (code == 429 or 500 <= code < 600)


retry_api = retry(
    retry=retry_if_exception(is_retryable),
    wait=wait_exponential_jitter(initial=1, max=60),
    stop=stop_after_attempt(6),
    reraise=True,
)


class GeminiEmbedder(Embedder):
    def __init__(self, model: str | None = None, dim: int | None = None, settings: Settings | None = None) -> None:
        from google import genai

        settings = settings or get_settings()
        self.model = model or settings.gemini_embed_model
        self.name = f"gemini:{self.model}"
        self.dim = dim or DEFAULT_DIM
        self._requested_dim = dim
        self._client = genai.Client(api_key=settings.require_gemini_key())

    @retry_api
    def _call(self, texts: list[str], task_type: str) -> np.ndarray:
        from google.genai import types

        cfg = types.EmbedContentConfig(task_type=task_type, output_dimensionality=self._requested_dim)
        resp = self._client.models.embed_content(model=self.model, contents=texts, config=cfg)
        return np.array([e.values for e in resp.embeddings], dtype=np.float32)

    def _embed_documents(self, texts: list[str]) -> np.ndarray:
        parts = [self._call(texts[i : i + BATCH_SIZE], "RETRIEVAL_DOCUMENT") for i in range(0, len(texts), BATCH_SIZE)]
        # Reduced-dimension Gemini vectors are not unit length, so we always normalise.
        return l2_normalize(np.vstack(parts))

    def embed_query(self, text: str) -> np.ndarray:
        return l2_normalize(self._call([text], "RETRIEVAL_QUERY"))[0]
