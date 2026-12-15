"""Draft candidate questions with Gemini for MANUAL review (section 11.1).

    python -m eval.generate_questions data/pdfs/paper.pdf --n 10 >> eval/datasets/candidates.jsonl

Every generated item must be reviewed and fixed by a human before it goes into questions.jsonl.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.core.config import get_settings
from app.ingestion.parsers import parse_pdf
from app.llm.gemini import GeminiClient

SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "gold_answer": {"type": "string"},
                    "gold_pages": {"type": "array", "items": {"type": "integer"}},
                    "question_type": {
                        "type": "string",
                        "enum": ["factual", "explanation", "synthesis", "unanswerable"],
                    },
                },
                "required": ["question", "gold_answer", "gold_pages", "question_type"],
            },
        }
    },
    "required": ["items"],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--n", type=int, default=10)
    args = ap.parse_args()
    pages = parse_pdf(args.pdf)
    text = "\n\n".join(f"[page {p}]\n{t}" for p, t in pages)[:200_000]
    prompt = (
        f"From the document below write {args.n} evaluation questions: ~40% factual lookup, 25% multi-sentence "
        "explanation, 20% multi-chunk synthesis, 15% UNANSWERABLE (plausible but not covered; gold_answer "
        "'UNANSWERABLE', gold_pages []). Include gold answers and supporting page numbers.\n\n" + text
    )
    llm = GeminiClient.for_tier("pro", get_settings())
    items = json.loads(llm.generate(prompt, temperature=0.3, json_schema=SCHEMA).text)["items"]
    for i, it in enumerate(items, start=1):
        print(json.dumps({"qid": f"{args.pdf.stem}-{i:03d}", "gold_doc": args.pdf.name, "reviewed": False, **it}))


if __name__ == "__main__":
    main()
