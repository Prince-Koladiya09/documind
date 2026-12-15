"""Automatic failure tagging using the PRD taxonomy (F1-F6) and before/after comparison (FR-29)."""

from __future__ import annotations

import re
from collections import Counter

import pandas as pd

TAGS = {
    "F1": "Chunking error",
    "F2": "Retrieval miss",
    "F3": "Ranking error",
    "F4": "Generation hallucination",
    "F5": "Over-refusal",
    "F6": "Parsing error",
}

_WORD = re.compile(r"[a-z0-9]+")


def token_overlap(reference: str, context: str) -> float:
    """Share of reference tokens that appear in context."""
    ref = set(_WORD.findall(reference.lower()))
    if not ref:
        return 1.0
    return len(ref & set(_WORD.findall(context.lower()))) / len(ref)


def garbled_ratio(text: str) -> float:
    """Share of non-alphanumeric, non-space characters: a cheap proxy for bad PDF extraction."""
    if not text:
        return 1.0
    bad = sum(1 for ch in text if not (ch.isalnum() or ch.isspace() or ch in ".,;:()-'\"%/[]"))
    return bad / len(text)


def _flag(row: dict, key: str) -> bool | None:
    v = row.get(key)
    if v is None or (isinstance(v, float) and v != v):  # None / NaN -> not measured (e.g. long-context mode)
        return None
    return bool(v)


def tag_failure(row: dict, *, k: int = 5, correct_threshold: int = 3, faith_threshold: float = 0.7) -> str | None:
    """Return one failure tag for a result row, or None if the question was handled acceptably.

    Expected row keys: answerable, gold_in_context, gold_in_candidates, gold_rank, correctness,
    faithfulness, abstained, context_text, gold_answer.
    """
    if not row.get("answerable", True):
        return "F4" if not row.get("abstained", False) else None  # confident answer to an unanswerable question
    ok = row.get("correctness", 0) >= correct_threshold and row.get("faithfulness", 0) >= faith_threshold
    if ok:
        return None
    in_cand, in_ctx = _flag(row, "gold_in_candidates"), _flag(row, "gold_in_context")
    ctx_text = row.get("context_text") or ""
    if in_cand is None:  # no retrieval stage (long-context baseline): only generation failures apply
        if row.get("abstained", False):
            return "F5"
        return "F4"
    if garbled_ratio(ctx_text) > 0.2:
        return "F6"
    if not in_cand:
        return "F2"
    if not in_ctx:
        return "F3"
    # Gold page was in the context.
    if row.get("abstained", False):
        return "F5"
    if row.get("faithfulness", 1) < faith_threshold:
        return "F4"
    if token_overlap(row.get("gold_answer") or "", ctx_text) < 0.5:
        return "F1"  # right page, but the answer text is split / cut off across chunks
    return "F4"


def tag_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["failure_tag"] = [tag_failure(r) for r in df.to_dict("records")]
    return df


def failure_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Counts per config and tag."""
    f = df.dropna(subset=["failure_tag"])
    if f.empty:
        return pd.DataFrame(columns=["config_id", *TAGS])
    pivot = f.groupby(["config_id", "failure_tag"]).size().unstack(fill_value=0)
    return pivot.reindex(columns=list(TAGS), fill_value=0).reset_index()


def before_after(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    """Count per tag before and after a fix, so findings show cause and effect."""
    b = Counter(before["failure_tag"].dropna())
    a = Counter(after["failure_tag"].dropna())
    return pd.DataFrame(
        [
            {"tag": t, "name": n, "before": b.get(t, 0), "after": a.get(t, 0), "delta": a.get(t, 0) - b.get(t, 0)}
            for t, n in TAGS.items()
        ]
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Compare failure tags between two benchmark result CSVs")
    ap.add_argument("before_csv")
    ap.add_argument("after_csv")
    args = ap.parse_args()
    print(before_after(pd.read_csv(args.before_csv), pd.read_csv(args.after_csv)).to_string(index=False))
