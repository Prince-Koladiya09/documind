# DocMind findings report (template)

Fill in only with numbers produced by `results/<run_id>/`. Record the commit, corpus, test-set size and judge model.

## Setup
- Corpus: N documents, M questions (mix: ...). Git commit: `...`. Judge model: `...`. Judge agreement with humans (n=20): `...`

## E1 to E10
For each experiment: question, variable, held constant, chart, table (with 95% CI), one-paragraph conclusion, and what
the differences do **not** support given the test-set size.

## Failure analysis
Tag counts before / after each fix (`eval.failure_analysis`), with 2 to 3 worked examples.

## Best configuration
Config YAML, Recall@5, faithfulness, hallucination rate, p95 latency, cost per 1,000 queries; comparison with the baseline.

## Limitations and next steps
