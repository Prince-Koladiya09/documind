"""Run one question through two configs side by side (FR-32)."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import api_client as api  # noqa: E402

st.set_page_config(page_title="DocMind · Compare", layout="wide")
st.title("Compare configurations")
configs = api.configs()
c1, c2 = st.columns(2)
a = c1.selectbox("Config A", configs, index=0)
b = c2.selectbox("Config B", configs, index=min(1, len(configs) - 1))
q = st.text_input("Question")
if st.button("Run both", disabled=not q):
    with st.spinner("Running..."):
        try:
            res = api.compare({"question": q, "config_ids": [a, b]})["results"]
        except Exception as exc:  # noqa: BLE001
            st.error(str(exc))
            st.stop()
    for col, cid in zip(st.columns(2), [a, b]):
        r = res[cid]
        with col:
            st.subheader(cid)
            st.markdown(r["answer"])
            st.caption(
                f"{r['timings_ms'].get('total', 0):.0f} ms · ${r['usage']['cost_usd']:.5f} · "
                f"{r['usage']['tokens_in']} in / {r['usage']['tokens_out']} out"
            )
            st.json({"timings_ms": r["timings_ms"], "citations": r["citations"]}, expanded=False)
            with st.expander("Sources"):
                for s in r["sources"]:
                    st.markdown(f"**{s['doc']} · p.{s['page']}** ({s['score']:.3f})")
                    st.text(s["text"][:600])
