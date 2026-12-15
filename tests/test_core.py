import pytest

from app.core.cache import SqliteCache, sha256
from app.core.config import MissingConfigError, PipelineConfig, Settings, deep_merge, list_configs, load_pipeline_config
from app.core.cost import BudgetExceeded, CostTracker, estimate_cost
from app.core.db import QueryLog
from app.embeddings.base import CachedEmbedder
from app.embeddings.hashing import HashingEmbedder


def test_settings_fail_fast_without_key():
    with pytest.raises(MissingConfigError):
        Settings().require_gemini_key()
    with pytest.raises(MissingConfigError):
        Settings(gemini_api_key="your_key_here").require_gemini_key()
    assert Settings(gemini_api_key="abc").require_gemini_key() == "abc"


def test_model_ids_come_from_settings():
    s = Settings(gemini_fast_model="flash-x", gemini_pro_model="pro-x")
    assert s.gemini_model_for("fast") == "flash-x" and s.gemini_model_for("pro") == "pro-x"
    with pytest.raises(MissingConfigError):
        Settings().gemini_model_for("fast")


def test_deep_merge_and_config_loading(settings):
    assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 9}}) == {"a": {"b": 9, "c": 2}}
    cfg = load_pipeline_config("hybrid_rerank_flash", settings)
    assert cfg.retriever.type == "hybrid" and cfg.reranker.top_n == 5 and cfg.store == "qdrant"
    assert "default" in list_configs(settings) and "pricing" not in list_configs(settings)
    with pytest.raises(FileNotFoundError):
        load_pipeline_config("nope", settings)


def test_all_shipped_configs_and_sweeps_validate(settings):
    from pathlib import Path

    import yaml

    for name in list_configs(settings):
        assert isinstance(load_pipeline_config(name, settings), PipelineConfig)
    root = Path(__file__).resolve().parents[1]
    for sweep in (root / "configs" / "sweeps").glob("*.yaml"):
        data = yaml.safe_load(sweep.read_text())
        base = yaml.safe_load((root / data["base"]).read_text())
        for v in data["variants"]:
            PipelineConfig.model_validate(deep_merge(base, v))


def test_cost_estimation_and_budget_cap():
    assert estimate_cost("gemini-x-flash", 1_000_000, 0) > 0
    assert estimate_cost("gemini-x-pro", 1000, 1000) > estimate_cost("gemini-x-flash", 1000, 1000)
    assert estimate_cost("unknown-model", 10, 10) == 0.0
    t = CostTracker(budget_usd=0.01)
    t.add(0.005)
    with pytest.raises(BudgetExceeded):
        t.add(0.006)


def test_sqlite_cache_roundtrip(tmp_path):
    c = SqliteCache(tmp_path / "c.sqlite")
    c.set_many({"a": b"1", "b": b"2"})
    assert c.get("a") == b"1" and c.get("zzz") is None
    assert c.get_many(["a", "b", "x"]) == {"a": b"1", "b": b"2"}
    assert sha256("a", "b") != sha256("ab", "")


def test_embedding_cache_hits(tmp_path):
    emb = CachedEmbedder(HashingEmbedder(), SqliteCache(tmp_path / "e.sqlite"))
    a = emb.embed_documents(["hello world", "foo bar", "hello world"])
    assert emb.misses == 2 and emb.hits == 1
    b = emb.embed_documents(["hello world", "foo bar"])
    assert emb.misses == 2 and emb.hits == 3
    assert a.shape == (3, 256) and (a[0] == b[0]).all()


def test_query_log(tmp_path):
    log = QueryLog(tmp_path / "q.sqlite")
    qid = log.log(
        question="q",
        config_id="c",
        retrieved_ids=["x"],
        answer="a",
        latency_ms=1.0,
        tokens_in=1,
        tokens_out=2,
        cost_usd=0.1,
    )
    rows = log.recent()
    assert rows[0]["query_id"] == qid and rows[0]["tokens_out"] == 2
