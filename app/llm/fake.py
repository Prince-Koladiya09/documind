"""Offline LLM used by tests and API-key-free demos. Echoes the first context sentence with a citation."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator

from app.llm.base import LLMClient, LLMResponse


class FakeLLM(LLMClient):
    def __init__(self, model: str = "fake-llm") -> None:
        self.model = model

    def _answer(self, prompt: str) -> str:
        m = re.search(r"\[doc: (.+?), p\.(\d+)\]\n(.+)", prompt)
        if not m:
            return "I don't know based on the provided documents."
        doc, page, text = m.groups()
        return f"{text.split('. ')[0].strip()} [{doc}, p.{page}]"

    def generate(
        self, prompt: str, *, system: str | None = None, temperature: float = 0.1, json_schema: dict | None = None
    ) -> LLMResponse:
        if json_schema:
            props = json_schema.get("properties", {})
            text = json.dumps(
                {
                    k: (1 if v.get("type") in ("integer", "number") else False if v.get("type") == "boolean" else "")
                    for k, v in props.items()
                }
            )
        else:
            text = self._answer(prompt)
        tin, tout = self.count_tokens(prompt), self.count_tokens(text)
        return LLMResponse(text=text, tokens_in=tin, tokens_out=tout, latency_ms=1.0, cost_usd=0.0, model=self.model)

    def stream(self, prompt: str, *, system: str | None = None, temperature: float = 0.1) -> Iterator[str]:
        for tok in self._answer(prompt).split(" "):
            yield tok + " "

    def count_tokens(self, text: str) -> int:
        return max(1, len(text) // 4)
