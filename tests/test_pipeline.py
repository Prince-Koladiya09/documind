import pytest

from app.core.config import PipelineConfig, deep_merge, load_pipeline_config
from app.ingestion.parsers import clean_text, parse_pdf
from app.pipeline import RAGPipeline


def offline(settings, **over):
    cfg = load_pipeline_config("offline_demo", settings).model_dump()
    return PipelineConfig.model_validate(deep_merge(cfg, over))


def test_parser_returns_pages_with_numbers(sample_pdf):
    pages = parse_pdf(sample_pdf)
    assert [p for p, _ in pages] == [1, 2, 3]
    assert "Photosynthesis" in pages[0][1]


def test_clean_text_dehyphenates():
    assert clean_text("trans-\nformer   model") == "transformer model"


def test_query_returns_cited_answer_with_usage_and_timings(pipeline, settings):
    res = pipeline.query("What does multi-head attention let the model do?", offline(settings))
    assert res.sources[0].page == 2
    assert res.citations and res.citations[0].page == 2 and res.citations[0].doc == "sample.pdf"
    assert res.citations[0].chunk_id is not None
    assert {"index_lookup", "retrieve", "generate", "total"} <= set(res.timings_ms)
    assert res.usage.tokens_in > 0 and res.query_id


@pytest.mark.parametrize("retriever", ["dense", "bm25", "hybrid"])
@pytest.mark.parametrize("chunker", ["fixed", "recursive", "semantic"])
def test_every_chunker_retriever_combination_runs(pipeline, settings, chunker, retriever):
    cfg = offline(settings, chunker={"type": chunker}, retriever={"type": retriever})
    rr = pipeline.retrieve("reciprocal rank fusion hybrid search", cfg)
    assert rr.context and rr.context[0].chunk.page == 3
    assert len(rr.ranked) >= len(rr.context)


def test_doc_filter_and_empty_registry(settings, sample_pdf):
    empty = RAGPipeline(settings)
    with pytest.raises(ValueError):
        empty.query("anything", offline(settings))
    doc = empty.ingest_pdf(sample_pdf)
    assert empty.retrieve("attention", offline(settings), doc_ids=[doc.doc_id]).context
    assert empty.retrieve("attention", offline(settings), doc_ids=["nope"]).context == []


def test_long_context_mode_uses_no_retrieval(pipeline, settings):
    res = pipeline.query("What is photosynthesis?", offline(settings, mode="long_context"))
    assert res.sources == [] and res.answer


def test_stream_yields_tokens_then_final_result(pipeline, settings):
    events = list(pipeline.stream_query("What is positional encoding?", offline(settings)))
    assert all("token" in e for e in events[:-1]) and events[-1]["done"]
    assert events[-1]["result"]["answer"].strip().startswith(("The", "Photo", "Rec", "I"))


def test_reingest_same_file_is_idempotent(pipeline, sample_pdf):
    n = len(pipeline.documents())
    pipeline.ingest_pdf(sample_pdf)
    assert len(pipeline.documents()) == n


def test_parse_citations():
    from app.ingestion.chunkers import Chunk
    from app.retrieval.base import Hit

    hits = [Hit(Chunk("c1", "d", "a.pdf", 3, "t", "x", 1), 1.0)]
    cites = RAGPipeline.parse_citations("Yes [a.pdf, p.3] and again [a.pdf, p.3] plus [b.pdf, p.9].", hits)
    assert [(c.doc, c.page, c.chunk_id) for c in cites] == [("a.pdf", 3, "c1"), ("b.pdf", 9, None)]


def test_cli_ingest_and_ask(monkeypatch, tmp_path, sample_pdf, capsys, settings):
    from app import cli

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    assert cli.main(["ingest", str(sample_pdf)]) == 0
    assert cli.main(["docs"]) == 0
    assert cli.main(["ask", "What does multi-head attention do?", "--config", "offline_demo"]) == 0
    out = capsys.readouterr().out
    assert "sample.pdf" in out and "p.2" in out
    assert cli.main(["ask", "x", "--config", "does_not_exist"]) == 1
