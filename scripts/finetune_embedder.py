"""Fine-tune a sentence-transformer with MultipleNegativesRankingLoss on Gemini-generated (question, passage) pairs
(FR-35/36, experiment E8).

    python -m scripts.finetune_embedder --pairs-per-chunk 1 --epochs 2

Leakage guard: chunks from documents that appear as `gold_doc` in the eval set are EXCLUDED from training, so the
base-vs-fine-tuned comparison is measured on unseen documents. Set --allow-eval-docs to override (not recommended).
Requires: requirements-ml.txt and a Gemini key (for pair generation).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from app.core.config import ChunkerCfg, get_settings
from app.ingestion.chunkers import make_chunker
from app.pipeline import RAGPipeline

PAIR_SCHEMA = {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]}


def synth_pairs(pipeline: RAGPipeline, exclude_titles: set[str], per_chunk: int, limit: int, seed: int) -> list[dict]:
    from app.llm.gemini import GeminiClient

    llm = GeminiClient.for_tier("fast", pipeline.settings)
    chunker = make_chunker(ChunkerCfg(type="recursive", size=300, overlap=30))
    chunks = []
    for d in pipeline.documents():
        if d.title in exclude_titles:
            continue
        chunks += chunker.chunk_pages(d.doc_id, d.title, pipeline.registry.pages(d.doc_id))
    random.Random(seed).shuffle(chunks)
    pairs = []
    for c in chunks[:limit]:
        for _ in range(per_chunk):
            prompt = f"Write one specific question that this passage answers. Do not copy phrases verbatim.\n\n{c.text}"
            q = json.loads(llm.generate(prompt, temperature=0.7, json_schema=PAIR_SCHEMA).text)["question"]
            pairs.append({"question": q, "passage": c.text})
    return pairs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--out", default="models/docmind-minilm-ft")
    ap.add_argument("--pairs-file", default="data/synthetic_pairs.jsonl")
    ap.add_argument("--questions", default="eval/datasets/questions.jsonl")
    ap.add_argument("--pairs-per-chunk", type=int, default=1)
    ap.add_argument("--limit", type=int, default=1500)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--allow-eval-docs", action="store_true")
    args = ap.parse_args()

    from sentence_transformers import InputExample, SentenceTransformer, losses
    from torch.utils.data import DataLoader

    random.seed(args.seed)
    pipeline = RAGPipeline(get_settings(), log_queries=False)
    exclude: set[str] = set()
    qpath = Path(args.questions)
    if qpath.exists() and not args.allow_eval_docs:
        exclude = {
            json.loads(line).get("gold_doc")
            for line in qpath.read_text().splitlines()
            if line.strip() and not line.startswith("//")
        } - {None}
    pf = Path(args.pairs_file)
    if not pf.exists():
        pairs = synth_pairs(pipeline, exclude, args.pairs_per_chunk, args.limit, args.seed)
        pf.parent.mkdir(parents=True, exist_ok=True)
        pf.write_text("\n".join(json.dumps(p) for p in pairs))
    pairs = [json.loads(line) for line in pf.read_text().splitlines() if line.strip()]
    print(f"Training on {len(pairs)} pairs (excluded eval docs: {sorted(exclude)})")

    model = SentenceTransformer(args.base_model)
    examples = [InputExample(texts=[p["question"], p["passage"]]) for p in pairs]
    loader = DataLoader(examples, shuffle=True, batch_size=args.batch_size)
    loss = losses.MultipleNegativesRankingLoss(model)
    model.fit(
        train_objectives=[(loader, loss)],
        epochs=args.epochs,
        warmup_steps=int(0.1 * len(loader)),
        output_path=args.out,
        show_progress_bar=True,
    )
    print(f"Saved fine-tuned model to {args.out}. Compare with: make benchmark SWEEP=configs/sweeps/e8_finetuned.yaml")


if __name__ == "__main__":
    main()
