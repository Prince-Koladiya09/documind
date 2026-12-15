"""Settings (from environment / .env) and typed pipeline configuration (from YAML)."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")


class MissingConfigError(RuntimeError):
    """Raised when a required setting (e.g. the Gemini API key) is missing."""


class Settings(BaseModel):
    gemini_api_key: str | None = None
    gemini_fast_model: str | None = None
    gemini_pro_model: str | None = None
    gemini_embed_model: str = "gemini-embedding-001"
    qdrant_url: str | None = None
    data_dir: Path = ROOT / "data"
    results_dir: Path = ROOT / "results"
    configs_dir: Path = ROOT / "configs"
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> Settings:
        e = os.environ
        return cls(
            gemini_api_key=e.get("GEMINI_API_KEY") or None,
            gemini_fast_model=e.get("GEMINI_FAST_MODEL") or None,
            gemini_pro_model=e.get("GEMINI_PRO_MODEL") or None,
            gemini_embed_model=e.get("GEMINI_EMBED_MODEL") or "gemini-embedding-001",
            qdrant_url=e.get("QDRANT_URL") or None,
            data_dir=Path(e.get("DOCMIND_DATA_DIR", ROOT / "data")),
            results_dir=Path(e.get("DOCMIND_RESULTS_DIR", ROOT / "results")),
            log_level=e.get("DOCMIND_LOG_LEVEL", "INFO"),
        )

    def require_gemini_key(self) -> str:
        if not self.gemini_api_key or self.gemini_api_key == "your_key_here":
            raise MissingConfigError(
                "GEMINI_API_KEY is not set. Create a key in Google AI Studio and put it in "
                "a local .env file (see .env.example)."
            )
        return self.gemini_api_key

    def gemini_model_for(self, tier: str) -> str:
        model = self.gemini_pro_model if tier == "pro" else self.gemini_fast_model
        if not model:
            var = "GEMINI_PRO_MODEL" if tier == "pro" else "GEMINI_FAST_MODEL"
            raise MissingConfigError(f"{var} is not set. See .env.example.")
        return model

    def ensure_dirs(self) -> None:
        for p in (self.data_dir, self.data_dir / "pdfs", self.data_dir / "parsed", self.results_dir):
            p.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    return Settings.from_env()


# ---------------------------------------------------------------- pipeline config
class ChunkerCfg(BaseModel):
    type: Literal["fixed", "recursive", "semantic"] = "recursive"
    size: int = 800  # tokens (estimated as chars / 4)
    overlap: int = 100


class RetrieverCfg(BaseModel):
    type: Literal["dense", "bm25", "hybrid"] = "dense"
    dense_k: int = 20
    bm25_k: int = 20
    fusion: Literal["rrf"] = "rrf"


class RerankerCfg(BaseModel):
    model: str = "BAAI/bge-reranker-base"
    top_n: int = 5


class LLMCfg(BaseModel):
    provider: str = "gemini"  # gemini | fake | hf_local
    tier: Literal["fast", "pro"] = "fast"
    temperature: float = 0.1
    model: str | None = None  # explicit override (needed for hf_local)


class PipelineConfig(BaseModel):
    config_id: str = "default"
    mode: Literal["rag", "long_context"] = "rag"
    chunker: ChunkerCfg = Field(default_factory=ChunkerCfg)
    embedder: str = "gemini"  # gemini | bge | e5 | minilm | hashing | hf:<name-or-path>
    embedding_dim: int | None = None  # optional Gemini output dimensionality (E10)
    store: Literal["faiss", "chroma", "qdrant"] = "faiss"
    retriever: RetrieverCfg = Field(default_factory=RetrieverCfg)
    reranker: RerankerCfg | None = None
    llm: LLMCfg = Field(default_factory=LLMCfg)
    top_k: int = 5


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_pipeline_config(name_or_path: str | Path, settings: Settings | None = None) -> PipelineConfig:
    """Load a config by file path or by name (looked up in configs/<name>.yaml)."""
    settings = settings or get_settings()
    p = Path(name_or_path)
    if not p.exists():
        p = settings.configs_dir / f"{name_or_path}.yaml"
    if not p.exists():
        raise FileNotFoundError(f"Config not found: {name_or_path}")
    data = load_yaml(p)
    data.setdefault("config_id", p.stem)
    return PipelineConfig.model_validate(data)


def list_configs(settings: Settings | None = None) -> list[str]:
    settings = settings or get_settings()
    return sorted(p.stem for p in settings.configs_dir.glob("*.yaml") if p.stem != "pricing")
