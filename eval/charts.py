"""Charts generated from real benchmark results (never hand-drawn)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

DEFAULT_METRICS = ["recall@k", "mrr", "ndcg@k", "faithfulness", "correctness", "latency_p95_ms", "cost_per_1k_usd"]


def bar_chart(summary: pd.DataFrame, metric: str, out: Path, title: str | None = None) -> bool:
    if metric not in summary.columns or summary[metric].dropna().empty:
        return False
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(summary["config_id"], summary[metric])
    ci_lo, ci_hi = f"{metric}_ci_lo", f"{metric}_ci_hi"
    if ci_lo in summary.columns:
        err = [summary[metric] - summary[ci_lo], summary[ci_hi] - summary[metric]]
        ax.errorbar(summary["config_id"], summary[metric], yerr=err, fmt="none", ecolor="black", capsize=3)
    ax.set_title(title or metric)
    ax.set_ylabel(metric)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return True


def make_charts(summary: pd.DataFrame, out_dir: str | Path, metrics: list[str] | None = None) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    made = []
    for m in metrics or DEFAULT_METRICS:
        p = out_dir / f"{m.replace('@', '_at_')}.png"
        if bar_chart(summary, m, p):
            made.append(p)
    return made
