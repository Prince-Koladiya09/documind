"""DocMind chat page (FR-31). Run with: streamlit run ui/Home.py"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
import api_client as api  # noqa: E402

# ---------------------------------------------------------------- display helpers
_LIST_START = re.compile(r"^(\d+(\.\d+)*\.?\s+\S|[•●▪\-–*]\s|\(\d+\)\s|\[\d+\]\s)")
_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+!|<>~$-])")


def _strip_diagram_noise(raw: str) -> str:
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if len(lines) < 25:
        return raw
    tiny = sum(1 for ln in lines if len(ln.split()) <= 2)
    if tiny / len(lines) < 0.8:
        return raw
    return "\n".join(ln for ln in lines if len(ln.split()) >= 6)


def _reflow(text: str) -> str:
    paragraphs: list[str] = []
    for block in re.split(r"\n\s*\n", text):
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue
        max_len = max(len(ln) for ln in lines)
        out = [lines[0]]
        for prev, cur in zip(lines, lines[1:]):
            if len(prev) < 0.7 * max_len or _LIST_START.match(cur):
                out.append(cur)
            else:
                out[-1] += " " + cur
        paragraphs.append(" ".join(out) if len(out) == 1 else "\n".join(out))
    return "\n\n".join(paragraphs)


def tidy_source(text: str, limit: int = 700) -> str:
    """Make a retrieved chunk readable: drop figure noise, rejoin wrapped lines, truncate."""
    text = _reflow(_strip_diagram_noise(text)).strip()
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0] + " …"
    return text


def as_quote(text: str) -> str:
    """Escape markdown characters and render as a blockquote."""
    safe = _MD_SPECIAL.sub(r"\\\1", text)
    return "\n".join("> " + ln if ln.strip() else ">" for ln in safe.split("\n"))


def fmt_answer(text: str) -> str:
    """Stop '$' from being rendered as LaTeX and keep citations on their own readable spacing."""
    return text.replace("$", "\\$")


# ---------------------------------------------------------------- page
st.set_page_config(page_title="DocMind", page_icon="📄", layout="wide")
st.title("📄 DocMind")
st.caption("Ask questions over your PDFs with cited answers, and swap the pipeline config on the fly.")

try:
    h = api.health()
    configs = api.configs()
except Exception as exc:  # noqa: BLE001
    st.error(f"Cannot reach the API at {api.API_URL}: {exc}")
    st.stop()

if not h["dependencies"]["gemini_api_key"]:
    st.warning("GEMINI_API_KEY is not set on the API server. Gemini configs will fail; use the `offline_demo` config.")

with st.sidebar:
    st.header("Documents")
    up = st.file_uploader("Upload PDF", type="pdf", accept_multiple_files=True)
    if up and st.button("Ingest"):
        for f in up:
            with st.spinner(f"Ingesting {f.name}..."):
                try:
                    st.success(f"{f.name}: {api.upload(f.name, f.getvalue())['num_pages']} pages")
                except Exception as exc:  # noqa: BLE001
                    st.error(str(exc))
    docs = api.documents()
    st.write(f"{len(docs)} document(s) indexed")
    chosen = st.multiselect(
        "Restrict to documents",
        [d["doc_id"] for d in docs],
        format_func=lambda i: next(d["title"] for d in docs if d["doc_id"] == i),
    )
    st.header("Configuration")
    cfg_id = st.selectbox("Preset", configs, index=configs.index("default") if "default" in configs else 0)
    with st.expander("Overrides"):
        tier = st.selectbox("Gemini tier", ["(preset)", "fast", "pro"])
        embedder = st.selectbox("Embedder", ["(preset)", "gemini", "bge", "e5", "minilm", "hashing"])
        chunker = st.selectbox("Chunking", ["(preset)", "fixed", "recursive", "semantic"])
        retriever = st.selectbox("Retriever", ["(preset)", "dense", "bm25", "hybrid"])
        store = st.selectbox("Vector store", ["(preset)", "faiss", "chroma", "qdrant"])
        top_k = st.slider("top_k", 1, 10, 5)

overrides: dict = {"top_k": top_k}
if tier != "(preset)":
    overrides["llm"] = {"tier": tier}
if embedder != "(preset)":
    overrides["embedder"] = embedder
if chunker != "(preset)":
    overrides["chunker"] = {"type": chunker}
if retriever != "(preset)":
    overrides["retriever"] = {"type": retriever}
if store != "(preset)":
    overrides["store"] = store

if "history" not in st.session_state:
    st.session_state.history = []
for m in st.session_state.history:
    with st.chat_message(m["role"]):
        st.markdown(fmt_answer(m["content"]) if m["role"] == "assistant" else m["content"])

if q := st.chat_input("Ask a question about your documents"):
    st.session_state.history.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    payload = {"question": q, "config_id": cfg_id, "config_overrides": overrides, "doc_ids": chosen or None}
    with st.chat_message("assistant"):
        result, box, acc = None, st.empty(), ""
        try:
            for ev in api.stream(payload):
                if "error" in ev:
                    msg = str(ev["error"])
                    if "503" in msg or "UNAVAILABLE" in msg or "429" in msg:
                        st.warning(
                            "Gemini is overloaded right now (temporary, not a bug in DocMind). "
                            "Wait a minute and ask again, or pick a different tier under Overrides."
                        )
                    else:
                        st.error(msg)
                    break
                if ev.get("reset"):
                    acc = ""
                    box.markdown("_Gemini connection dropped, retrying…_")
                    continue
                if ev.get("done"):
                    result = ev["result"]
                else:
                    acc += ev["token"]
                    box.markdown(fmt_answer(acc) + "▌")
            box.markdown(fmt_answer(acc))
        except Exception as exc:  # noqa: BLE001
            st.error(f"Request failed: {exc}")
        if acc and not result:
            acc += "\n\n_(answer interrupted)_"
            box.markdown(fmt_answer(acc))
            st.session_state.history.append({"role": "assistant", "content": acc})
        if result:
            st.session_state.history.append({"role": "assistant", "content": acc})
            u, t = result["usage"], result["timings_ms"]
            st.caption(
                f"⏱ {t.get('total', 0):.0f} ms · {u['tokens_in']} in / {u['tokens_out']} out tokens · "
                f"${u['cost_usd']:.5f} · config `{result['config_id']}`"
            )
            shown = [(s, tidy_source(s["text"])) for s in result["sources"]]
            shown = [(s, txt) for s, txt in shown if txt]
            with st.expander(f"Sources ({len(shown)})"):
                for i, (s, txt) in enumerate(shown, start=1):
                    with st.container(border=True):
                        st.markdown(f"**{i}. {s['doc']}** · page {s['page']} · relevance {s['score']:.2f}")
                        st.markdown(as_quote(txt))
