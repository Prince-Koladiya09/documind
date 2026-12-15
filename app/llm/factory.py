from __future__ import annotations

from app.core.config import LLMCfg, Settings
from app.core.cost import CostTracker
from app.llm.base import LLMClient


def build_llm(cfg: LLMCfg, settings: Settings, tracker: CostTracker | None = None) -> LLMClient:
    if cfg.provider == "gemini":
        from app.llm.gemini import GeminiClient

        model = cfg.model or settings.gemini_model_for(cfg.tier)
        return GeminiClient(model, settings=settings, tracker=tracker)
    if cfg.provider == "fake":
        from app.llm.fake import FakeLLM

        return FakeLLM()
    if cfg.provider == "hf_local":
        from app.llm.hf_local import HFLocalClient

        if not cfg.model:
            raise ValueError("llm.model is required for provider hf_local")
        return HFLocalClient(cfg.model)
    raise ValueError(f"Unknown LLM provider: {cfg.provider} (OpenAI/Claude/Cohere adapters are P2 - add them here)")
