"""Gemini adapter for Flash and Pro tiers: retries, fallback model, response cache, token/cost/latency tracking."""

from __future__ import annotations

import json
import os
import random
import time
from collections.abc import Iterator

from app.core.cache import SqliteCache, sha256
from app.core.config import Settings, get_settings
from app.core.cost import CostTracker, estimate_cost
from app.embeddings.gemini import is_retryable, retry_api
from app.llm.base import LLMClient, LLMResponse

STREAM_ATTEMPTS = 4  # per model, before the first token arrives


class GeminiClient(LLMClient):
    def __init__(
        self, model: str, settings: Settings | None = None, tracker: CostTracker | None = None, use_cache: bool = True
    ) -> None:
        from google import genai

        settings = settings or get_settings()
        self.model = model
        self.fallback_model = os.environ.get("GEMINI_FALLBACK_MODEL") or None
        self.tracker = tracker
        self._client = genai.Client(api_key=settings.require_gemini_key())
        self._cache = SqliteCache(settings.data_dir / "llm_cache.sqlite") if use_cache else None

    @classmethod
    def for_tier(cls, tier: str, settings: Settings | None = None, **kw) -> GeminiClient:
        settings = settings or get_settings()
        return cls(settings.gemini_model_for(tier), settings=settings, **kw)

    def _config(self, system: str | None, temperature: float, json_schema: dict | None):
        from google.genai import types

        kwargs: dict = {"temperature": temperature}
        if system:
            kwargs["system_instruction"] = system
        if json_schema:
            kwargs["response_mime_type"] = "application/json"
            kwargs["response_json_schema"] = json_schema
        return types.GenerateContentConfig(**kwargs)

    @retry_api
    def _generate(self, prompt: str, cfg):
        return self._client.models.generate_content(model=self.model, contents=prompt, config=cfg)

    def generate(
        self, prompt: str, *, system: str | None = None, temperature: float = 0.1, json_schema: dict | None = None
    ) -> LLMResponse:
        key = sha256(self.model, prompt, system or "", f"{temperature}", json.dumps(json_schema or {}, sort_keys=True))
        if self._cache and (hit := self._cache.get(key)):
            d = json.loads(hit)
            return LLMResponse(**{**d, "cached": True, "cost_usd": 0.0, "latency_ms": 0.0})
        start = time.perf_counter()
        resp = self._generate(prompt, self._config(system, temperature, json_schema))
        latency = (time.perf_counter() - start) * 1000
        usage = resp.usage_metadata
        tin = int(getattr(usage, "prompt_token_count", 0) or 0)
        tout = int(getattr(usage, "candidates_token_count", 0) or 0)
        cost = estimate_cost(self.model, tin, tout)
        out = LLMResponse(
            text=resp.text or "", tokens_in=tin, tokens_out=tout, latency_ms=latency, cost_usd=cost, model=self.model
        )
        if self._cache:
            self._cache.set(
                key,
                json.dumps(
                    {
                        "text": out.text,
                        "tokens_in": tin,
                        "tokens_out": tout,
                        "latency_ms": latency,
                        "cost_usd": cost,
                        "model": self.model,
                    }
                ).encode(),
            )
        if self.tracker:
            self.tracker.add(cost)
        return out

    def _stream_models(self) -> list[str]:
        models = [self.model]
        if self.fallback_model and self.fallback_model != self.model:
            models.append(self.fallback_model)
        return models

    def stream(self, prompt: str, *, system: str | None = None, temperature: float = 0.1) -> Iterator[str]:
        """Stream tokens. Retries (with backoff) and falls back to another model while no token has been sent.

        If the connection breaks *after* tokens were already yielded, the error is re-raised so the caller
        can discard the partial answer and start over (see RAGPipeline.stream_query).
        """
        cfg = self._config(system, temperature, None)
        last_exc: BaseException | None = None
        for model in self._stream_models():
            for attempt in range(STREAM_ATTEMPTS):
                started = False
                try:
                    for chunk in self._client.models.generate_content_stream(
                        model=model, contents=prompt, config=cfg
                    ):
                        if chunk.text:
                            started = True
                            yield chunk.text
                    return
                except Exception as exc:  # noqa: BLE001
                    if started or not is_retryable(exc):
                        raise
                    last_exc = exc
                    time.sleep(min(2**attempt + random.random(), 10))
        if last_exc:
            raise last_exc

    def count_tokens(self, text: str) -> int:
        return int(self._client.models.count_tokens(model=self.model, contents=text).total_tokens or 0)