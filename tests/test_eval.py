import json
from pathlib import Path

import pandas as pd
import pytest

from app.core.config import Settings
from app.llm.base import LLMResponse
from app.llm.fake import FakeLLM
from app.pipeline import RAGPipeline
from eval.failure_analysis import before_after, failure_counts, garbled_ratio, tag_dataframe, tag_failure
from eval.judge import Judge, calibration_report
from eval.run_benchmark import expand_sweep, load_questions, run, summarise

ROOT = Path(__file__).resolve().parents[1]


class ScriptedJudge(FakeLLM):
    """Judge LLM returning fixed JSON, to exercise the full benchmark path offline."""

    def generate(self, prompt, *, system=None, temperature=0.1, json_schema=None):
        abstained = "I don't know" in prompt.split("ANSWER:")[-1]
        d = {
            "faithfulness": 0.9,
            "relevance": 4,
            "correctness": 1 if abstained else 4,
            "abstained": abstained,
            "unsupported_claims": 0,
            "reasoning": "ok",
        }
        return LLMResponse(text=json.dumps(d), model="judge")


def test_judge_parses_and_clamps():
    class Bad(FakeLLM):
        def generate(self, *a, **k):
            return LLMResponse(
                text='```json\n{"faithfulness": 7, "relevance": 9, "correctness": 0, "abstained": true,'
                ' "unsupported_claims": 2, "reasoning": "x"}\n```'
            )

    r = Judge(Bad()).score("q", "gold", "ctx", "ans")
    assert (r.faithfulness, r.relevance, r.correctness, r.abstained) == (1.0, 5, 1, True)


def test_judge_survives_invalid_json():
    class Junk(FakeLLM):
        def generate(self, *a, **k):
            return LLMResponse(text="not json")

    r = Judge(Junk()).score("q", "g", "c", "a")
    assert r.faithfulness == 0.0 and r.correctness == 1


def test_calibration_report():
    h = [{"correctness": c} for c in (5, 4, 3, 2, 1)]
    assert calibration_report(h, h)["cohens_kappa"] == pytest.approx(1.0)
    j = [{"correctness": c} for c in (5, 3, 3, 4, 1)]
    rep = calibration_report(h, j)
    assert rep["exact_agreement"] == pytest.approx(0.6) and rep["within_1_agreement"] == pytest.approx(0.8)


BASE = {
    "answerable": True,
    "gold_in_candidates": True,
    "gold_in_context": True,
    "correctness": 1,
    "faithfulness": 0.9,
    "abstained": False,
    "context_text": "alpha beta gamma",
    "gold_answer": "alpha beta",
}


@pytest.mark.parametrize(
    "patch,tag",
    [
        ({"correctness": 5}, None),
        ({"gold_in_candidates": False}, "F2"),
        ({"gold_in_context": False}, "F3"),
        ({"abstained": True}, "F5"),
        ({"faithfulness": 0.2}, "F4"),
        ({"gold_answer": "zeta eta theta"}, "F1"),
        ({"context_text": "@@##$$%%^^&&**"}, "F6"),
        ({"answerable": False, "abstained": False}, "F4"),
        ({"answerable": False, "abstained": True}, None),
    ],
)
def test_tag_failure(patch, tag):
    assert tag_failure({**BASE, **patch}) == tag


def test_tag_failure_without_retrieval_info():
    row = {**BASE, "gold_in_candidates": float("nan"), "gold_in_context": float("nan")}
    assert tag_failure(row) == "F4"
    assert garbled_ratio("") == 1.0


def test_failure_counts_and_before_after():
    df = tag_dataframe(
        pd.DataFrame(
            [{**BASE, "config_id": "a", "gold_in_candidates": False}, {**BASE, "config_id": "a", "correctness": 5}]
        )
    )
    assert failure_counts(df).loc[0, "F2"] == 1
    after = df.copy()
    after["failure_tag"] = None
    ba = before_after(df, after).set_index("tag")
    assert ba.loc["F2", "before"] == 1 and ba.loc["F2", "after"] == 0 and ba.loc["F2", "delta"] == -1


def write_questions(path: Path):
    items = [
        {
            "qid": "t1",
            "question": "What does multi-head attention do?",
            "gold_answer": "attend to subspaces",
            "gold_doc": "sample.pdf",
            "gold_pages": [2],
            "question_type": "factual",
        },
        {
            "qid": "t2",
            "question": "What is reciprocal rank fusion?",
            "gold_answer": "merges ranked lists",
            "gold_doc": "sample.pdf",
            "gold_pages": [3],
            "question_type": "explanation",
        },
        {
            "qid": "t3",
            "question": "Who won the 1998 football world cup?",
            "gold_answer": None,
            "gold_doc": None,
            "gold_pages": [],
            "question_type": "unanswerable",
        },
        {"_template": True, "qid": "skip", "question": "x"},
    ]
    path.write_text("\n".join(json.dumps(i) for i in items))


def test_load_questions_skips_templates(tmp_path):
    q = tmp_path / "q.jsonl"
    write_questions(q)
    assert [i["qid"] for i in load_questions(q)] == ["t1", "t2", "t3"]
    shipped = load_questions(ROOT / "eval/datasets/questions.jsonl")
    assert shipped == []  # shipped rows are templates only


def test_expand_sweep():
    cfgs = expand_sweep(
        {
            "base": "configs/offline_demo.yaml",
            "variants": [{"config_id": "a"}, {"config_id": "b", "retriever": {"type": "dense"}}],
        },
        ROOT,
    )
    assert [c.config_id for c in cfgs] == ["a", "b"] and cfgs[1].retriever.type == "dense"


def run_smoke(tmp_path, settings: Settings, sample_pdf, with_judge: bool):
    pipe = RAGPipeline(settings, log_queries=False)
    pipe.ingest_pdf(sample_pdf)
    q = tmp_path / "q.jsonl"
    write_questions(q)
    out = run(
        ROOT / "configs/sweeps/smoke_offline.yaml",
        q,
        budget_usd=1.0,
        k=3,
        skip_judge=not with_judge,
        settings=settings,
        pipeline=pipe,
        judge_llm=ScriptedJudge() if with_judge else None,
        out_dir=tmp_path / "out",
    )
    return out


def test_benchmark_without_judge(tmp_path, settings, sample_pdf, monkeypatch):
    monkeypatch.chdir(ROOT)
    out = run_smoke(tmp_path, settings, sample_pdf, with_judge=False)
    summary = pd.read_csv(out / "summary.csv")
    assert set(summary["config_id"]) == {"smoke_dense", "smoke_hybrid"}
    assert (summary["recall@k"] >= 0.5).all() and (summary["latency_p95_ms"] > 0).all()
    meta = json.loads((out / "results.json").read_text())["meta"]
    assert meta["status"] == "complete" and meta["seed"] == 42 and "git_commit" in meta
    assert (out / "charts").exists()


def test_benchmark_with_judge_and_failure_tags(tmp_path, settings, sample_pdf, monkeypatch):
    monkeypatch.chdir(ROOT)
    out = run_smoke(tmp_path, settings, sample_pdf, with_judge=True)
    df = pd.read_csv(out / "results.csv")
    assert {"faithfulness", "correctness", "failure_tag"} <= set(df.columns)
    s = summarise(df)
    assert "hallucination_rate_unanswerable" in s.columns
    assert "failures" in json.loads((out / "results.json").read_text())
