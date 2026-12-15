# Evaluation guide

## Test set
60 to 100 questions over 15 to 25 papers: factual lookup 40%, explanation 25%, multi-chunk synthesis 20%,
unanswerable 15%. Draft with `python -m eval.generate_questions`, then **review every item by hand**.
Format: see `eval/datasets/README.md`.

## Metrics (`eval/metrics.py`)
| Metric | Definition here |
| --- | --- |
| Recall@k / Hit rate | 1 if any gold page of the gold document appears in the top-k, averaged over answerable questions |
| MRR | 1 / rank of the first relevant chunk |
| nDCG@k | binary relevance, normalised by the ideal ranking for the number of gold pages |
| Faithfulness | judge: fraction of answer claims supported by the retrieved context |
| Relevance, Correctness | judge: 1 to 5 |
| Hallucination rate | share of **unanswerable** questions the model did not abstain on; `unsupported_claim_rate` reports 1 - faithfulness on the rest |
| Latency p50 / p95, tokens, cost per 1,000 queries | end-to-end per query, from provider usage metadata and `configs/pricing.yaml` |

Relevance is judged at **page level** (gold document + gold page), as in the PRD, so a chunk counts as a hit if it comes
from a gold page. Summaries include bootstrap 95% confidence intervals (`*_ci_lo`, `*_ci_hi`).

## Judge reliability
Fixed rubric (`app/prompts/templates.py`), temperature 0, JSON-schema output, and a Pro-tier model as judge (use a different
model from the one under test where possible). Calibrate: label 20 answers yourself in `data/judge_calibration.jsonl`
(`{"question","gold_answer","context","answer","human":{"correctness":1-5}}`) and run
`python -m scripts.calibrate_judge data/judge_calibration.jsonl` to get exact agreement, within-1 agreement and Cohen's kappa.
Report these numbers next to every judged result.

## Failure taxonomy (`eval/failure_analysis.py`)
| Tag | Rule used for automatic tagging (applied only to failed answers) |
| --- | --- |
| F6 Parsing error | retrieved context is dominated by non-text characters (> 20%) |
| F2 Retrieval miss | no gold page in the candidate pool |
| F3 Ranking error | gold page in the candidate pool but not in the context sent to the LLM |
| F5 Over-refusal | gold page in context, but the model abstained |
| F4 Generation hallucination | gold page in context but faithfulness is low; also any confident answer to an unanswerable question |
| F1 Chunking error | gold page in context but the gold answer's words are mostly absent from it (answer split or cut off) |

These are heuristics for triage. Spot-check tagged cases by hand before writing conclusions.
Compare before and after a fix with `python -m eval.failure_analysis before/results.csv after/results.csv`.

## Reproducibility
Seeds are fixed (42), configs are stored in `results.json`, and every run records the git commit. Commit a lock file with
published results. LLM responses are cached on disk, so re-running an identical sweep does not re-spend budget.
