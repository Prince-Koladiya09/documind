"""Prompt templates: grounded RAG answering and the LLM-as-judge rubric."""

from __future__ import annotations

from app.ingestion.chunkers import Chunk

RAG_SYSTEM = (
    "You are DocMind, a careful research assistant. Answer ONLY from the provided context. "
    "Cite every factual claim with the source in the exact form [doc, p.N], using the document name and page "
    "shown in the context headers. If the context does not contain the answer, reply exactly: "
    '"I don\'t know based on the provided documents." Never use outside knowledge.'
)

RAG_TEMPLATE = """Context:
{context}

Question: {question}

Answer concisely with citations in the form [doc, p.N]."""

LONG_CONTEXT_TEMPLATE = """Full document text (page-delimited):
{context}

Question: {question}

Answer concisely with citations in the form [doc, p.N]. If the answer is not in the document, reply exactly:
"I don't know based on the provided documents.\""""


def format_context(chunks: list[Chunk]) -> str:
    return "\n\n".join(f"[doc: {c.title}, p.{c.page}]\n{c.text}" for c in chunks)


def build_rag_prompt(question: str, chunks: list[Chunk]) -> str:
    return RAG_TEMPLATE.format(context=format_context(chunks), question=question)


def build_long_context_prompt(question: str, pages: list[tuple[str, int, str]]) -> str:
    ctx = "\n\n".join(f"[doc: {t}, p.{p}]\n{x}" for t, p, x in pages if x)
    return LONG_CONTEXT_TEMPLATE.format(context=ctx, question=question)


JUDGE_SYSTEM = (
    "You are a strict, impartial evaluator of retrieval-augmented answers. Follow the rubric exactly and "
    "return only JSON matching the schema. Do not reward length or confident tone."
)

JUDGE_TEMPLATE = """Rubric:
- faithfulness (0.0-1.0): fraction of factual claims in the ANSWER supported by the CONTEXT.
  1.0 if there are no claims (e.g. a pure refusal).
- relevance (1-5): how directly the ANSWER addresses the QUESTION (1 = off-topic, 5 = fully on point).
- correctness (1-5): agreement with the GOLD ANSWER (1 = contradicts/missing, 5 = equivalent). If the question is
  unanswerable (GOLD ANSWER is "UNANSWERABLE"), give 5 only if the answer clearly says it does not know, else 1.
- abstained (bool): true if the ANSWER declines or says it does not know.
- unsupported_claims (int): number of claims in the ANSWER not supported by the CONTEXT.
- reasoning (string): one or two sentences.

QUESTION: {question}

GOLD ANSWER: {gold_answer}

CONTEXT:
{context}

ANSWER:
{answer}
"""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "faithfulness": {"type": "number"},
        "relevance": {"type": "integer"},
        "correctness": {"type": "integer"},
        "abstained": {"type": "boolean"},
        "unsupported_claims": {"type": "integer"},
        "reasoning": {"type": "string"},
    },
    "required": ["faithfulness", "relevance", "correctness", "abstained", "unsupported_claims", "reasoning"],
}
