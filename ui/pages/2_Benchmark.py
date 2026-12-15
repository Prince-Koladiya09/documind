"""Charts and tables from stored benchmark results (FR-33)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import api_client as api  # noqa: E402

st.set_page_config(page_title="DocMind · Benchmarks", layout="wide")
st.title("Benchmark results")
runs = api.benchmark_runs()
if not runs:
    st.info("No runs yet. Run `make benchmark SWEEP=configs/sweeps/e1_chunking.yaml` first.")
    st.stop()
run_id = st.selectbox("Run", runs)
data = api.benchmark(run_id)
meta = data["meta"]
st.caption(
    f"commit `{meta['git_commit']}` · {meta['n_questions']} questions · {meta['n_configs']} configs · "
    f"spent ${meta['spent_usd']:.3f} · status: {meta['status']}"
)
summary = pd.DataFrame(data["summary"])
st.dataframe(summary, use_container_width=True)
for group, cols in {
    "Retrieval": ["recall@k", "mrr", "ndcg@k"],
    "Answer quality": ["faithfulness", "correctness"],
    "Efficiency": ["latency_p95_ms", "cost_per_1k_usd"],
}.items():
    cols = [c for c in cols if c in summary.columns]
    if cols:
        st.subheader(group)
        st.bar_chart(summary.set_index("config_id")[cols])
if data.get("failures"):
    st.subheader("Failure taxonomy (counts)")
    st.dataframe(pd.DataFrame(data["failures"]).set_index("config_id"), use_container_width=True)
