"""Attention-head visualisation with BertViz for the embedding model (FR-38).

python -m scripts.visualize_attention --text "Attention is all you need" --out results/attention_head_view.html
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--text", default="The Transformer relies entirely on self-attention to compute representations.")
    ap.add_argument("--out", default="results/attention_head_view.html")
    ap.add_argument("--view", choices=["head", "model"], default="head")
    args = ap.parse_args()

    from bertviz import head_view, model_view
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model, output_attentions=True)
    inputs = tok(args.text, return_tensors="pt")
    attention = model(**inputs).attentions
    tokens = tok.convert_ids_to_tokens(inputs["input_ids"][0])
    view = head_view if args.view == "head" else model_view
    html = view(attention, tokens, html_action="return")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(html.data if hasattr(html, "data") else str(html), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
