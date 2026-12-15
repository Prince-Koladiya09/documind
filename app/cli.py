"""Command-line interface (Week 1 milestone: ask a question over a PDF and get a cited answer).

python -m app.cli ingest data/pdfs/paper.pdf
python -m app.cli ask "What is multi-head attention?" --config default
python -m app.cli docs
"""

from __future__ import annotations

import argparse
import json

from app.core.config import MissingConfigError, get_settings, load_pipeline_config
from app.core.logging import setup_logging
from app.pipeline import RAGPipeline


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="docmind", description="DocMind command-line interface")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_ing = sub.add_parser("ingest", help="Ingest one or more PDFs")
    p_ing.add_argument("pdfs", nargs="+")
    p_ask = sub.add_parser("ask", help="Ask a question over the ingested documents")
    p_ask.add_argument("question")
    p_ask.add_argument("--config", default="default", help="config name in configs/ or a YAML path")
    p_ask.add_argument("--json", action="store_true", help="print the full JSON result")
    sub.add_parser("docs", help="List ingested documents")
    args = ap.parse_args(argv)

    settings = get_settings()
    setup_logging("WARNING")
    pipe = RAGPipeline(settings)
    try:
        if args.cmd == "ingest":
            for path in args.pdfs:
                d = pipe.ingest_pdf(path)
                print(f"ingested {d.title} ({d.num_pages} pages) as {d.doc_id}")
        elif args.cmd == "docs":
            for d in pipe.documents():
                print(f"{d.doc_id}  {d.title}  ({d.num_pages} pages)")
        else:
            res = pipe.query(args.question, load_pipeline_config(args.config, settings))
            if args.json:
                print(json.dumps(res.model_dump(), indent=2))
            else:
                print(res.answer)
                print("\nSources:", ", ".join(f"{c.doc} p.{c.page}" for c in res.citations) or "(none cited)")
                u = res.usage
                total = res.timings_ms.get("total", 0)
                tokens = f"{u.tokens_in} in / {u.tokens_out} out"
                print(f"[{total:.0f} ms | {tokens} | ${u.cost_usd:.5f}]")
    except (MissingConfigError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
