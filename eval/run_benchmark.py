"""One-command benchmark sweep (FR-30).

    python -m eval.run_benchmark --sweep configs/sweeps/e1_chunking.yaml --budget-usd 5

Writes results/<run_id>/{results.csv, summary.csv, results.json, charts/*.png}.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from app.core.config import PipelineConfig, Settings, deep_merge, get_settings, load_yaml
from app.core.cost import BudgetExceeded, CostTracker
from app.core.logging import get_logger, setup_logging
from app.llm.base import LLMClient
from app.pipeline import RAGPipeline
from app.prompts.templates import format_context
from eval import metrics as M
from eval.charts import make_charts
from eval.failure_analysis import failure_counts, tag_dataframe
from eval.judge import Judge

log = get_logger("benchmark")
SEED = 42


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def load_questions(path: str | Path) -> list[dict]:
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("//"):
                d = json.loads(line)
                if d.get("_template"):  # skip placeholder rows shipped in the sample file
                    continue
                items.append(d)
    return items


def expand_sweep(sweep: dict, root: Path) -> list[PipelineConfig]:
    base = load_yaml(root / sweep["base"]) if "base" in sweep else {}
    configs = []
    for v in sweep["variants"]:
        configs.append(PipelineConfig.model_validate(deep_merge(base, v)))
    return configs


def run_config(
    pipeline: RAGPipeline, cfg: PipelineConfig, items: list[dict], judge: Judge | None, k: int
) -> list[dict]:
    rows = []
    for it in items:
        answerable = it.get("question_type") != "unanswerable"
        res, rr = pipeline.query_with_retrieval(it["question"], cfg)
        row: dict = {
            "qid": it["qid"],
            "config_id": cfg.config_id,
            "question_type": it.get("question_type"),
            "answerable": answerable,
            "question": it["question"],
            "gold_answer": it.get("gold_answer"),
            "answer": res.answer,
            "latency_ms": res.timings_ms.get("total", 0.0),
            "tokens_in": res.usage.tokens_in,
            "tokens_out": res.usage.tokens_out,
            "cost_usd": res.usage.cost_usd,
            **{f"t_{s}_ms": v for s, v in res.timings_ms.items() if s != "total"},
        }
        if rr is not None:
            ranked = [(h.chunk.title, h.chunk.page) for h in rr.ranked]
            cand = [(h.chunk.title, h.chunk.page) for h in rr.candidates]
            ctx = [(h.chunk.title, h.chunk.page) for h in rr.context]
            if answerable:
                gp = it.get("gold_pages", [])
                flags = M.relevance_flags(ranked, it.get("gold_doc"), gp)
                row.update(
                    {
                        "recall@k": M.recall_at_k(flags, k),
                        "mrr": M.reciprocal_rank(flags),
                        "ndcg@k": M.ndcg_at_k(flags, k, n_relevant=max(1, len(gp))),
                        "hit": M.hit_rate_at_k(flags, k),
                        "gold_in_candidates": any(M.relevance_flags(cand, it.get("gold_doc"), gp)),
                        "gold_in_context": any(M.relevance_flags(ctx, it.get("gold_doc"), gp)),
                    }
                )
            row["context_text"] = format_context([h.chunk for h in rr.context])
        else:
            row["context_text"] = ""
        if judge is not None:
            ctx = row["context_text"] or "(long-context baseline: full document was provided to the model)"
            j = judge.score(it["question"], it.get("gold_answer"), ctx, res.answer)
            row.update(
                {
                    "faithfulness": j.faithfulness,
                    "relevance": j.relevance,
                    "correctness": j.correctness,
                    "abstained": j.abstained,
                    "unsupported_claims": j.unsupported_claims,
                    "judge_cost_usd": j.cost_usd,
                }
            )
        rows.append(row)
    return rows


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for cid, g in df.groupby("config_id", sort=False):
        ans = g[g["answerable"]]
        s: dict = {"config_id": cid, "n": len(g)}
        for m in ("recall@k", "mrr", "ndcg@k", "hit"):
            if m in ans:
                s[m] = M.mean(ans[m].tolist())
                s[f"{m}_ci_lo"], s[f"{m}_ci_hi"] = M.bootstrap_ci(ans[m].dropna().tolist())
        for m in ("faithfulness", "relevance", "correctness"):
            if m in g:
                s[m] = M.mean(ans[m].tolist())
        if "abstained" in g:
            un = g[~g["answerable"]]
            s["hallucination_rate_unanswerable"] = (
                M.mean((~un["abstained"].astype(bool)).astype(float).tolist()) if len(un) else float("nan")
            )
            s["unsupported_claim_rate"] = (
                M.mean((1 - ans["faithfulness"]).tolist()) if "faithfulness" in ans else float("nan")
            )
        lat = g["latency_ms"].tolist()
        s.update(
            {
                "latency_p50_ms": M.percentile(lat, 50),
                "latency_p95_ms": M.percentile(lat, 95),
                "tokens_in_mean": g["tokens_in"].mean(),
                "tokens_out_mean": g["tokens_out"].mean(),
                "cost_per_1k_usd": g["cost_usd"].mean() * 1000,
            }
        )
        out.append(s)
    return pd.DataFrame(out)


def run(
    sweep_path: Path,
    questions: Path,
    budget_usd: float | None,
    k: int,
    skip_judge: bool,
    settings: Settings | None = None,
    pipeline: RAGPipeline | None = None,
    judge_llm: LLMClient | None = None,
    out_dir: Path | None = None,
) -> Path:
    settings = settings or get_settings()
    random.seed(SEED)
    np.random.seed(SEED)
    sweep = load_yaml(sweep_path)
    configs = expand_sweep(sweep, Path.cwd())
    items = load_questions(questions)
    if not items:
        raise SystemExit(f"No questions found in {questions}. See eval/datasets/README.md.")
    tracker = CostTracker(budget_usd)
    pipeline = pipeline or RAGPipeline(settings, tracker=tracker, log_queries=False)
    pipeline.tracker = tracker
    judge = None
    if not skip_judge:
        if judge_llm is None:
            from app.llm.gemini import GeminiClient

            judge_llm = GeminiClient.for_tier("pro", settings, tracker=tracker)
        judge = Judge(judge_llm)

    run_id = f"{sweep.get('name', sweep_path.stem)}_{datetime.now(UTC):%Y%m%d_%H%M%S}"
    out_dir = out_dir or settings.results_dir / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    status = "complete"
    t0 = time.time()
    try:
        for cfg in configs:
            log.info("config_start", extra={"fields": {"config_id": cfg.config_id}})
            rows += run_config(pipeline, cfg, items, judge, k)
    except BudgetExceeded as exc:
        status = f"stopped: {exc}"
        log.warning("budget_exceeded", extra={"fields": {"detail": str(exc)}})
    df = tag_dataframe(pd.DataFrame(rows)) if (rows and judge) else pd.DataFrame(rows)
    df.to_csv(out_dir / "results.csv", index=False)
    summary = summarise(df) if not df.empty else pd.DataFrame()
    summary.to_csv(out_dir / "summary.csv", index=False)
    meta = {
        "run_id": run_id,
        "status": status,
        "git_commit": git_commit(),
        "seed": SEED,
        "k": k,
        "n_questions": len(items),
        "n_configs": len(configs),
        "spent_usd": tracker.spent_usd,
        "budget_usd": budget_usd,
        "duration_s": round(time.time() - t0, 1),
        "configs": [c.model_dump() for c in configs],
    }
    payload: dict = {
        "meta": meta,
        "summary": json.loads(summary.to_json(orient="records")) if not summary.empty else [],
    }
    if judge and not df.empty:
        payload["failures"] = json.loads(failure_counts(df).to_json(orient="records"))
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2))
    if not summary.empty:
        make_charts(summary, out_dir / "charts")
    log.info("benchmark_done", extra={"fields": meta})
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Run a DocMind benchmark sweep")
    ap.add_argument("--sweep", required=True, type=Path, help="Sweep YAML (see configs/sweeps/)")
    ap.add_argument("--questions", type=Path, default=Path("eval/datasets/questions.jsonl"))
    ap.add_argument("--budget-usd", type=float, default=5.0, help="Hard spend cap for the run")
    ap.add_argument("--k", type=int, default=5, help="k for Recall@k / nDCG@k")
    ap.add_argument("--skip-judge", action="store_true", help="Retrieval + efficiency metrics only (no judge cost)")
    args = ap.parse_args()
    settings = get_settings()
    setup_logging(settings.log_level)
    out = run(args.sweep, args.questions, args.budget_usd, args.k, args.skip_judge, settings)
    print(f"Results written to {out}")


if __name__ == "__main__":
    main()
