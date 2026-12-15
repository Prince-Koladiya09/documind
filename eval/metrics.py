"""Retrieval and efficiency metrics (FR-24, FR-28) plus bootstrap confidence intervals."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence


def relevance_flags(ranked: Sequence[tuple[str, int]], gold_doc: str | None, gold_pages: Sequence[int]) -> list[int]:
    """1 where a ranked ``(doc_title_or_id, page)`` matches the gold document and one of its pages."""
    pages = set(gold_pages)
    return [int((gold_doc is None or d == gold_doc) and p in pages) for d, p in ranked]


def recall_at_k(flags: Sequence[int], k: int) -> float:
    """Per-question Recall@k as the PRD defines it: 1 if any gold page appears in the top-k."""
    return float(any(flags[:k]))


hit_rate_at_k = recall_at_k  # identical at question level; averaged over questions it is the hit rate


def reciprocal_rank(flags: Sequence[int]) -> float:
    for i, f in enumerate(flags, start=1):
        if f:
            return 1.0 / i
    return 0.0


def ndcg_at_k(flags: Sequence[int], k: int, n_relevant: int | None = None) -> float:
    top = flags[:k]
    dcg = sum(f / math.log2(i + 2) for i, f in enumerate(top))
    total_rel = n_relevant if n_relevant is not None else sum(flags)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, total_rel)))
    return dcg / ideal if ideal > 0 else 0.0


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    pos = (len(s) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def bootstrap_ci(values: Sequence[float], n: int = 1000, alpha: float = 0.05, seed: int = 42) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean; avoids over-claiming small differences on a small test set."""
    vals = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if len(vals) < 2:
        m = vals[0] if vals else float("nan")
        return m, m
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(vals, k=len(vals))) / len(vals) for _ in range(n))
    return means[int(alpha / 2 * n)], means[int((1 - alpha / 2) * n) - 1]


def mean(values: Sequence[float]) -> float:
    vals = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return sum(vals) / len(vals) if vals else float("nan")
