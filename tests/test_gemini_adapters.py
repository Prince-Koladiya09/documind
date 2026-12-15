"""Gemini adapters tested against a mocked SDK client (no network, no API key)."""

import types as T
from unittest.mock import MagicMock

import numpy as np
import pytest
from tenacity import wait_none

from app.core.config import Settings
from app.core.cost import CostTracker
from app.embeddings.gemini import GeminiEmbedder, is_retryable
from app.llm.gemini import GeminiClient


class Err(Exception):
    def __init__(self, code):
        self.code = code


@pytest.fixture()
def cfg(tmp_path):
    return Settings(
        gemini_api_key="k", gemini_fast_model="gemini-test-flash", gemini_pro_model="gemini-test-pro", data_dir=tmp_path
    )


def usage(tin=1000, tout=100):
    return T.SimpleNamespace(prompt_token_count=tin, candidates_token_count=tout)


def test_is_retryable():
    assert is_retryable(Err(429)) and is_retryable(Err(503)) and not is_retryable(Err(400))
    assert not is_retryable(ValueError("x"))


def test_llm_retries_on_429_tracks_cost_and_caches(cfg, monkeypatch):
    monkeypatch.setattr(GeminiClient._generate.retry, "wait", wait_none())
    calls = {"n": 0}

    def gen(**kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise Err(429)
        return T.SimpleNamespace(text="answer [a.pdf, p.1]", usage_metadata=usage())

    tracker = CostTracker(1.0)
    llm = GeminiClient.for_tier("fast", cfg, tracker=tracker)
    llm._client = MagicMock()
    llm._client.models.generate_content.side_effect = gen
    r = llm.generate("hello", system="sys")
    assert calls["n"] == 2 and (r.tokens_in, r.tokens_out) == (1000, 100)
    assert r.cost_usd > 0 and tracker.spent_usd == pytest.approx(r.cost_usd) and r.model == "gemini-test-flash"
    again = llm.generate("hello", system="sys")
    assert again.cached and again.cost_usd == 0.0 and calls["n"] == 2  # served from the response cache


def test_llm_does_not_retry_client_errors(cfg, monkeypatch):
    monkeypatch.setattr(GeminiClient._generate.retry, "wait", wait_none())
    llm = GeminiClient("m", cfg, use_cache=False)
    llm._client = MagicMock()
    llm._client.models.generate_content.side_effect = Err(400)
    with pytest.raises(Err):
        llm.generate("x")
    assert llm._client.models.generate_content.call_count == 1


def test_llm_stream_and_count_tokens(cfg):
    llm = GeminiClient("m", cfg, use_cache=False)
    llm._client = MagicMock()
    llm._client.models.generate_content_stream.return_value = [
        T.SimpleNamespace(text="a"),
        T.SimpleNamespace(text=""),
        T.SimpleNamespace(text="b"),
    ]
    llm._client.models.count_tokens.return_value = T.SimpleNamespace(total_tokens=42)
    assert list(llm.stream("p")) == ["a", "b"] and llm.count_tokens("p") == 42


def test_llm_json_mode_passes_schema(cfg):
    llm = GeminiClient("m", cfg, use_cache=False)
    llm._client = MagicMock()
    llm._client.models.generate_content.return_value = T.SimpleNamespace(text="{}", usage_metadata=usage())
    llm.generate("p", temperature=0.0, json_schema={"type": "object"})
    conf = llm._client.models.generate_content.call_args.kwargs["config"]
    assert conf.response_mime_type == "application/json" and conf.temperature == 0.0


def test_embedder_batches_normalises_and_uses_task_types(cfg):
    emb = GeminiEmbedder(settings=cfg, dim=256)
    emb._client = MagicMock()
    emb._client.models.embed_content.side_effect = lambda **kw: T.SimpleNamespace(
        embeddings=[T.SimpleNamespace(values=[3.0, 4.0] + [0.0] * 254) for _ in kw["contents"]]
    )
    v = emb.embed_documents(["a"] * 150)
    q = emb.embed_query("q")
    calls = emb._client.models.embed_content.call_args_list
    assert len(calls) == 3 and v.shape == (150, 256)
    assert [c.kwargs["config"].task_type for c in calls] == [
        "RETRIEVAL_DOCUMENT",
        "RETRIEVAL_DOCUMENT",
        "RETRIEVAL_QUERY",
    ]
    assert all(c.kwargs["config"].output_dimensionality == 256 for c in calls)
    assert np.allclose(np.linalg.norm(v, axis=1), 1) and np.isclose(np.linalg.norm(q), 1)
