"""Filter failed questions by diagnosed root cause (FR-34)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import api_client as api  # noqa: E402

TAGS = {
    "F1": "Chunking error",
    "F2": "Retrieval miss",
    "F3": "Ranking error",
    "F4": "Generation hallucination",
    "F5": "Over-refusal",
    "F6": "Parsing error",
}

st.set_page_config(page_title="DocMind · Failures", layout="wide")
st.title("Failure explorer")
runs = api.benchmark_runs()
if not runs:
    st.info("No benchmark runs available.")
    st.stop()
df = pd.DataFrame(api.benchmark(st.selectbox("Run", runs)).get("rows", []))
if df.empty or "failure_tag" not in df:
    st.info("This run has no failure tags (run it with the judge enabled).")
    st.stop()
f = df.dropna(subset=["failure_tag"])
cfg = st.multiselect("Config", sorted(f["config_id"].unique()), default=sorted(f["config_id"].unique()))
tag = st.multiselect("Root cause", list(TAGS), default=list(TAGS), format_func=lambda t: f"{t} {TAGS[t]}")
view = f[f["config_id"].isin(cfg) & f["failure_tag"].isin(tag)]
st.write(f"{len(view)} failed question(s)")
for _, r in view.iterrows():
    with st.expander(f"[{r['failure_tag']}] {r['config_id']} · {r['question'][:90]}"):
        st.markdown(f"**Gold:** {r.get('gold_answer')}")
        st.markdown(f"**Answer:** {r['answer']}")
        st.caption(f"correctness {r.get('correctness')} · faithfulness {r.get('faithfulness')}")
