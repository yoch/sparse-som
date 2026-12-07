"""Tests of the tie-aware recall@k (run: python -m pytest demo/molecular-atlas)."""

from fractions import Fraction
from itertools import combinations

import numpy as np
import pytest

from retrieval_metrics import kth_thresholds, recall_at_k


def recall(ref_sims, cands, k):
    """Production recall for candidate reference indices ``cands``."""
    ref_sims = np.asarray(ref_sims, dtype=np.float64)
    kth, n_above = kth_thresholds(ref_sims, k)
    return recall_at_k(ref_sims[list(cands)], kth[0], n_above[0], k)


def oracle(ref_sims, cands, k):
    """Best recall over every admissible top-k set, by enumeration.

    A set of k references is an admissible top-k when no reference outside it
    is strictly more similar than one inside it.
    """
    n = len(ref_sims)
    best = 0
    for top in combinations(range(n), k):
        inside = set(top)
        worst_in = min(ref_sims[i] for i in top)
        if any(ref_sims[j] > worst_in for j in range(n) if j not in inside):
            continue
        best = max(best, len(inside & set(cands)))
    return best / k


def test_regression_missed_better_neighbors_with_surplus_ties():
    # k = 5: three references strictly above the threshold, all missed;
    # five references tied at the threshold, all found. The former count,
    # min(k, #candidates >= t_k) / k, gave 1.0.
    sims = [0.9, 0.8, 0.7] + [0.5] * 5 + [0.1, 0.0]
    cands = [3, 4, 5, 6, 7]
    assert recall(sims, cands, 5) == pytest.approx(2 / 5)
    assert oracle(sims, cands, 5) == pytest.approx(2 / 5)


def test_no_ties_at_threshold():
    sims = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
    assert recall(sims, [0, 2, 5], 3) == pytest.approx(2 / 3)
    assert recall(sims, [3, 4, 5], 3) == 0.0


def test_all_scores_tied():
    sims = [0.25] * 8
    assert recall(sims, [6], 5) == pytest.approx(1 / 5)
    assert recall(sims, [0, 1, 2, 3, 4, 5, 6], 5) == 1.0
    assert recall(sims, [0, 1, 2, 3, 4, 5, 6], 1) == 1.0


def test_empty_candidates():
    assert recall([0.9, 0.5, 0.5, 0.1], [], 1) == 0.0
    assert recall([0.9, 0.5, 0.5, 0.1], [], 3) == 0.0


def test_full_admissible_top_k():
    sims = [0.9, 0.7, 0.5, 0.5, 0.5, 0.2]
    # the strictly better ones plus any one of the three tied at 0.5
    for tied in (2, 3, 4):
        assert recall(sims, [0, 1, tied, 5], 3) == 1.0
    # more tied candidates than places left: capped
    assert recall(sims, [0, 2, 3, 4], 3) == pytest.approx(2 / 3)


def test_k_equals_one():
    sims = [0.6, 0.6, 0.3]
    assert recall(sims, [1], 1) == 1.0
    assert recall(sims, [2], 1) == 0.0
    sims = [0.8, 0.6, 0.6]
    assert recall(sims, [1, 2], 1) == 0.0


def test_k_out_of_range():
    with pytest.raises(ValueError):
        kth_thresholds(np.zeros(3), 0)
    with pytest.raises(ValueError):
        kth_thresholds(np.zeros(3), 4)


def test_matches_oracle_on_random_tied_cases():
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(400):
        n = int(rng.integers(1, 10))
        # few distinct values: many ties
        sims = rng.integers(0, 4, size=n) / 4.0
        cands = [int(i) for i in np.flatnonzero(rng.random(n) < 0.5)]
        for k in range(1, n + 1):
            assert recall(sims, cands, k) == pytest.approx(oracle(sims, cands, k))
            checked += 1
    assert checked > 1000


def test_tanimoto_ratios_compare_exactly():
    # equal ratios of integers <= 2048 round to the same float64, distinct ones
    # stay apart: exact equality finds exactly the ties of the exact fractions
    rng = np.random.default_rng(1)
    union = rng.integers(1, 2049, size=4000)
    inter = rng.integers(0, union + 1)
    floats = inter.astype(np.float64) / union.astype(np.float64)
    fracs = [Fraction(int(a), int(b)) for a, b in zip(inter, union)]
    order = np.argsort(floats, kind="stable")
    for i, j in zip(order[:-1], order[1:]):
        assert (floats[i] == floats[j]) == (fracs[i] == fracs[j])
        assert fracs[i] <= fracs[j]
