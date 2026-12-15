"""Provider-agnostic LLM client interface (FR-16)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any


@dataclass
class LLMResponse:
    text: str
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    model: str = ""
    cached: bool = False
    raw: dict[str, Any] = field(default_factory=dict)


class LLMClient(ABC):
    model: str

    @abstractmethod
    def generate(
        self, prompt: str, *, system: str | None = None, temperature: float = 0.1, json_schema: dict | None = None
    ) -> LLMResponse: ...

    @abstractmethod
    def stream(self, prompt: str, *, system: str | None = None, temperature: float = 0.1) -> Iterator[str]: ...

    @abstractmethod
    def count_tokens(self, text: str) -> int: ...
