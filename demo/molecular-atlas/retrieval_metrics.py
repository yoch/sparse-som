"""Tie-aware recall@k for the molecular atlas benchmarks (numpy only).

For a query, let t_k be the k-th best similarity to the reference molecules,
A the references strictly more similar than t_k and B those tied with it.
Every admissible set of k nearest neighbors holds all of A and k - |A|
molecules of B. The recall of a candidate set C is the best one over these
admissible sets:

    hits = |C ∩ A| + min(|C ∩ B|, k - |A|),    recall@k = hits / k

so a tied candidate never stands in for a missed, strictly more similar one.

Ties are found by exact float equality. The similarities are binary Tanimoto
values, ratios of integers of at most 2048 (the fingerprint length) computed by
one float64 division: two equal ratios round to the same float, and two
distinct ones differ by at least 1 / 2048**2, far more than a rounding error.
A tolerance would merge distinct similarities into false ties.
"""

import numpy as np


def kth_thresholds(sims: np.ndarray, k: int):
    """t_k and |A| for each row of ``sims`` (queries × references)."""
    sims = np.atleast_2d(np.asarray(sims))
    if not 1 <= k <= sims.shape[1]:
        raise ValueError(f"k must be in [1, {sims.shape[1]}], got {k}")
    kth = -np.partition(-sims, k - 1, axis=1)[:, k - 1]
    n_above = np.count_nonzero(sims > kth[:, None], axis=1)
    return kth, n_above


def recall_at_k(cand_sims: np.ndarray, kth: float, n_above: int, k: int) -> float:
    """Recall@k of the candidates whose similarities to the query are ``cand_sims``.

    ``kth`` and ``n_above`` come from :func:`kth_thresholds` for the same query;
    the candidates must be distinct reference molecules.
    """
    cand_sims = np.asarray(cand_sims)
    above = int(np.count_nonzero(cand_sims > kth))
    tied = int(np.count_nonzero(cand_sims == kth))
    return (above + min(tied, k - int(n_above))) / k
