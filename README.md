# DocMind

**A Gemini-powered RAG system that is also a benchmarking platform.** Ask questions over your PDFs and get answers with
page-level citations, then run the *same* questions through different chunking strategies, embedding models, vector
stores, retrievers and Gemini tiers to see which choices actually win on retrieval quality, answer quality, latency and cost.

> Status: the full pipeline, API, UI, evaluation harness and CI are implemented and tested offline (78 tests, ~90% coverage
> of core modules). **No benchmark numbers are published here yet**: they come from running the harness on your corpus
> with your own Gemini key. See [Results](#results) and [Honest limitations](#honest-limitations).

## Quick start

```bash
git clone <your-repo-url> docmind && cd docmind
python -m venv .venv && source .venv/bin/activate
make install                      # core + dev deps, installs pre-commit
cp .env.example .env              # then add GEMINI_API_KEY and verify the model ids (see below)

python -m app.cli ingest data/pdfs/your_paper.pdf
python -m app.cli ask "What problem does the paper solve?"      # cited answer in the terminal

make api                          # FastAPI on :8000  (docs at /docs)
make ui                           # Streamlit on :8501
```

**No API key yet?** Everything runs offline with the `offline_demo` config (hashing embedder + stub LLM):
`python -m app.cli ask "..." --config offline_demo`. It proves the plumbing, not answer quality.

**Docker:** `docker compose up --build` starts the API (:8000), UI (:8501) and Qdrant (:6333).
Add `INSTALL_ML=true` to also bake in the open embedders and the re-ranker (large image).

### Gemini setup

1. Create a key in [Google AI Studio](https://aistudio.google.com/apikey) and put it in `.env` (git-ignored).
2. **Check the current model list in the Gemini API docs** and set `GEMINI_FAST_MODEL`, `GEMINI_PRO_MODEL` and
   `GEMINI_EMBED_MODEL` in `.env`. The ids in `.env.example` are examples; model names change and are never hard-coded.
3. Update `configs/pricing.yaml` with current prices (it carries an `as_of` date) before quoting cost figures.

The app fails fast with a clear message if the key or model ids are missing.

## Architecture

```mermaid
flowchart LR
  PDF[PDF upload] --> ING[1 Ingestion<br/>PyMuPDF to pdfplumber<br/>fixed / recursive / semantic]
  ING --> EMB[2 Embedding<br/>Gemini, bge, e5, MiniLM<br/>disk cache]
  EMB --> VS[3 Vector store<br/>FAISS, Chroma, Qdrant]
  Q[Question] --> RET[4 Retrieval<br/>dense, BM25, hybrid RRF<br/>cross-encoder rerank]
  VS --> RET
  RET --> GEN[5 Generation<br/>Gemini Flash / Pro<br/>cited answer]
  GEN --> EVAL[6 Evaluation<br/>metrics, LLM judge,<br/>failure taxonomy]
  EVAL --> DASH[7 Dashboard<br/>Streamlit]
```

More diagrams (query sequence, failure-analysis loop, roadmap) are in [`docs/architecture.md`](docs/architecture.md).

Every component is chosen by a YAML config, never by code changes:

```yaml
config_id: hybrid_rerank_flash
chunker:   {type: recursive, size: 800, overlap: 100}
embedder:  gemini                       # gemini | bge | e5 | minilm | hf:<path> | hashing
store:     qdrant                       # faiss | chroma | qdrant
retriever: {type: hybrid, dense_k: 20, bm25_k: 20, fusion: rrf}
reranker:  {model: BAAI/bge-reranker-base, top_n: 5}
llm:       {provider: gemini, tier: fast, temperature: 0.1}
```

## Running benchmarks

```bash
# 1. ingest your corpus (15-25 PDFs), 2. write eval/datasets/questions.jsonl (see eval/datasets/README.md)
make benchmark SWEEP=configs/sweeps/e1_chunking.yaml                      # retrieval + answer quality + cost
make benchmark SWEEP=configs/sweeps/e4_hybrid.yaml ARGS="--skip-judge"    # retrieval + latency only (free)
```

Each run writes `results/<run_id>/{results.csv, summary.csv, results.json, charts/}`, tagged with the git commit, seed and
config. A hard budget cap (`--budget-usd`, default 5) stops the run gracefully and saves partial results. The Streamlit
**Benchmark** and **Failure explorer** pages read these files.

| Experiment | Sweep file | Needs `requirements-ml.txt` |
| --- | --- | --- |
| E1 chunking strategy | `e1_chunking.yaml` | no |
| E2 embedding models | `e2_embedders.yaml` | yes |
| E3 chunk size | `e3_chunk_size.yaml` | no |
| E4 dense vs BM25 vs hybrid | `e4_hybrid.yaml` | no |
| E5 re-ranking | `e5_rerank.yaml` | yes |
| E6 Gemini Flash vs Pro | `e6_gemini_tiers.yaml` | no |
| E7 RAG vs long context | `e7_rag_vs_long_context.yaml` | no |
| E8 base vs fine-tuned embedder | `e8_finetuned.yaml` | yes (train first: `python -m scripts.finetune_embedder`) |
| E9 4-bit local LLM vs Gemini | `e9_quantized.yaml` | yes, plus a CUDA GPU |
| E10 embedding dimensionality | `e10_dimensionality.yaml` | no |

Details on metrics, the judge, calibration and the failure taxonomy: [`docs/evaluation.md`](docs/evaluation.md).

## API

| Method | Endpoint | Purpose |
| --- | --- | --- |
| POST | `/documents` | Upload and ingest a PDF |
| GET | `/documents` | List ingested documents |
| POST | `/query` | Answer, citations, timings, usage and cost |
| POST | `/query/stream` | Same, as server-sent events |
| POST | `/compare` | One question through 2+ configs |
| POST | `/benchmark/run` | Start a sweep (async job, returns `job_id`) |
| GET | `/benchmark/{run_id}` | Job status or stored results |
| GET | `/health` | Health and dependency check |

Extras: `GET /configs`, `GET /benchmark` (list runs). `config_overrides` on `/query` deep-merges into a named config.

## Repository layout

```
app/        api/ core/ ingestion/ embeddings/ stores/ retrieval/ llm/ prompts/  + pipeline.py, cli.py
eval/       metrics.py judge.py run_benchmark.py failure_analysis.py charts.py generate_questions.py datasets/
ui/         Home.py (chat) + pages/ (Compare, Benchmark, Failure explorer)
scripts/    finetune_embedder.py visualize_attention.py calibrate_judge.py
notebooks/  walkthroughs for fine-tuning and attention visualisation
configs/    presets, sweeps/ (E1-E10), pricing.yaml
tests/      offline test suite (hashing embedder + stub LLM, mocked Gemini SDK)
.github/    CI (lint, tests+coverage, secret scan, docker build), image publishing, dependabot
```

## Development

```bash
make lint    # ruff check + format check
make test    # 78 offline tests, no API key needed
make cov     # coverage report (CI fails under 70%)
```

CI (`.github/workflows/ci.yml`) runs lint, tests on Python 3.11 and 3.12, a gitleaks secret scan and a Docker build.
Never commit `.env`; `.gitignore`, `pre-commit` (gitleaks, private-key detection) and CI all guard against it.

## Results

Not yet measured. After your runs, paste the generated charts from `results/<run_id>/charts/` here and fill in
[`docs/findings_report_template.md`](docs/findings_report_template.md). Only quote numbers that are reproducible from a
recorded config and commit. Success targets from the PRD (to be replaced with measured values): Recall@5 >= 0.85,
>= 15 points over the fixed-chunk/dense baseline, faithfulness >= 0.90, hallucination rate < 10%, p95 latency < 6 s.

## Honest limitations

- **Orchestration is custom, not LlamaIndex or LangChain.** The PRD allows either; the pipeline here is a small, explicit
  implementation so every stage is individually timed, swappable and benchmarkable. Adapters for either framework can
  slot in behind the same `Embedder`, `VectorStore` and `Retriever` interfaces.
- **RAGAS is not integrated**; answer metrics come from the custom Gemini judge (fixed rubric, temperature 0, JSON schema).
- **Tested vs. not tested.** Tested: chunkers, retrieval (dense/BM25/hybrid), FAISS, Chroma and Qdrant adapters, the
  pipeline, API, UI pages, metrics, judge parsing, failure tagging and the benchmark runner, plus the Gemini adapters
  against a mocked SDK. **Not run against the real services:** live Gemini calls, the Hugging Face adapters
  (bge/e5/MiniLM), the cross-encoder re-ranker, fine-tuning, BertViz and the 4-bit local LLM (they need model
  downloads or GPUs), and the Docker images. Expect to fix small issues the first time you run those.
- **Chunk sizes are estimated tokens** (characters / 4), not tokenizer-exact.
- OpenAI / Claude / Cohere adapters (P2) are not included; add them in `app/llm/factory.py`.
- Dependency versions are ranges that resolve on Python 3.11 and 3.12. For exact reproducibility, commit a lock file
  (`pip freeze > requirements.lock`) with your published results.
- Judge scores are noisy and biased. Calibrate on 20 hand-labelled answers (`scripts/calibrate_judge.py`) and report the
  agreement; the harness reports bootstrap confidence intervals, so avoid over-claiming small differences.

## License

MIT, see [LICENSE](LICENSE).
