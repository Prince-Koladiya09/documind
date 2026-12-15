# Evaluation dataset

`questions.jsonl` holds one JSON object per line. The three rows shipped here are **templates**
(`"_template": true`) and are skipped by the harness; replace them with 60 to 100 reviewed questions over your corpus
(15 to 25 arXiv papers). The templates mention the "Attention Is All You Need" paper only as an example, so check every
gold answer and page against your own PDF copy.

| field | meaning |
| --- | --- |
| `qid` | unique id |
| `question` | the question |
| `gold_answer` | reference answer (`null` for unanswerable) |
| `gold_doc` | file name of the supporting PDF, must equal the ingested document title |
| `gold_pages` | 1-indexed supporting pages (`[]` for unanswerable) |
| `question_type` | `factual` (40%), `explanation` (25%), `synthesis` (20%), `unanswerable` (15%) |

Workflow: `python -m eval.generate_questions data/pdfs/x.pdf --n 10` drafts candidates with Gemini, then **review and fix
every item by hand** before adding it here. Calibrate the judge by labelling 20 answers yourself (see `docs/evaluation.md`).
