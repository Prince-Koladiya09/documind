import math

import pytest

from eval import metrics as M


def test_relevance_flags():
    ranked = [("a.pdf", 1), ("a.pdf", 3), ("b.pdf", 3)]
    assert M.relevance_flags(ranked, "a.pdf", [3]) == [0, 1, 0]
    assert M.relevance_flags(ranked, None, [3]) == [0, 1, 1]


def test_recall_and_hit():
    assert M.recall_at_k([0, 0, 1], 3) == 1.0
    assert M.recall_at_k([0, 0, 1], 2) == 0.0


def test_mrr():
    assert M.reciprocal_rank([0, 0, 1]) == pytest.approx(1 / 3)
    assert M.reciprocal_rank([0, 0, 0]) == 0.0


def test_ndcg():
    assert M.ndcg_at_k([1, 0, 0], 3) == pytest.approx(1.0)
    assert M.ndcg_at_k([0, 1, 0], 3, n_relevant=1) == pytest.approx(1 / math.log2(3))
    assert M.ndcg_at_k([0, 0, 0], 3) == 0.0


def test_percentile():
    vals = [1, 2, 3, 4, 5]
    assert M.percentile(vals, 50) == 3
    assert M.percentile(vals, 95) == pytest.approx(4.8)
    assert math.isnan(M.percentile([], 50))


def test_bootstrap_ci_contains_mean_and_is_deterministic():
    vals = [0, 1, 1, 0, 1, 1, 1, 0, 1, 1]
    lo, hi = M.bootstrap_ci(vals)
    assert lo <= M.mean(vals) <= hi
    assert (lo, hi) == M.bootstrap_ci(vals)
