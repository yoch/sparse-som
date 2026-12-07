"""Budget-matched retrieval comparison of the SOM, PCA-2D and UMAP-2D views (numpy only).

Candidates of a query:

- SOM: the reference molecules whose winning unit lies within Chebyshev
  distance ``r`` of the query's winning unit on the torus. Each cell is
  counted once, even when the neighborhood wraps onto itself.
- PCA-2D and UMAP-2D: the ``B`` reference molecules nearest to the query in
  the 2D projection, where ``B`` is the number of SOM candidates of that
  same query at that radius. Distances are ``dx*dx + dy*dy`` in float64 on
  the exported (rounded) coordinates. A tie on the distance is broken by the
  lower reference index, which says nothing about chemistry.

The SOM candidates of a cell are taken as a whole: they are never ordered by
a jitter or by their true similarity. The atlas page applies the same rules in
JavaScript to the same exported numbers.
"""

import numpy as np

from retrieval_metrics import kth_thresholds, recall_at_k


def torus_cells(u: int, r: int, H: int, W: int) -> np.ndarray:
    """Units within Chebyshev distance ``r`` of unit ``u`` on an H x W torus,
    each once, in increasing order."""
    if r < 0:
        raise ValueError(f"radius must be >= 0, got {r}")
    y, x = divmod(int(u), W)
    rows = {(y + dy) % H for dy in range(-r, r + 1)}
    cols = {(x + dx) % W for dx in range(-r, r + 1)}
    return np.array(sorted(ny * W + nx for ny in rows for nx in cols), dtype=np.int64)


def cell_members(ref_units: np.ndarray, n_units: int):
    """Reference rows per unit, in increasing row order."""
    order = np.argsort(ref_units, kind="stable")
    bounds = np.searchsorted(ref_units[order], np.arange(n_units + 1))
    return [order[bounds[u]:bounds[u + 1]] for u in range(n_units)]


def som_candidates(unit: int, r: int, members, H: int, W: int, exclude: int = -1) -> np.ndarray:
    """Reference rows in the radius-``r`` neighborhood of ``unit``, sorted, without ``exclude``."""
    cells = torus_cells(unit, r, H, W)
    cands = np.sort(np.concatenate([members[c] for c in cells]))
    return cands[cands != exclude] if exclude >= 0 else cands


def sq_dists_2d(Z_ref: np.ndarray, z: np.ndarray) -> np.ndarray:
    """dx*dx + dy*dy, the expression the page evaluates in JavaScript."""
    dx = Z_ref[:, 0] - z[0]
    dy = Z_ref[:, 1] - z[1]
    return dx * dx + dy * dy


def rank_2d(Z_ref: np.ndarray, z: np.ndarray, exclude: int = -1) -> np.ndarray:
    """Reference rows by increasing 2D distance to ``z``, ties by lower row, without ``exclude``."""
    d = sq_dists_2d(Z_ref, z)
    order = np.lexsort((np.arange(len(d)), d))
    return order[order != exclude] if exclude >= 0 else order


def nearest_2d(Z_ref: np.ndarray, z: np.ndarray, budget: int, exclude: int = -1) -> np.ndarray:
    """The ``budget`` reference rows nearest to ``z`` in 2D (see :func:`rank_2d`)."""
    return rank_2d(Z_ref, z, exclude)[:budget]


def count_stats(counts) -> dict:
    c = np.asarray(counts, dtype=np.float64)
    q = np.percentile(c, [10, 25, 50, 75, 90])
    return {
        "mean": round(float(c.mean()), 2), "median": round(float(q[2]), 1),
        "std": round(float(c.std()), 2), "p10": round(float(q[0]), 1), "p25": round(float(q[1]), 1),
        "p75": round(float(q[3]), 1), "p90": round(float(q[4]), 1),
        "min": int(c.min()), "max": int(c.max()),
    }


class Retrieval:
    """Exact Tanimoto ground truth of the held-out queries against the references."""

    def __init__(self, tanimoto: np.ndarray, ks=(1, 5, 10)):
        self.sim = tanimoto
        self.ks = tuple(ks)
        self.kth, self.n_above = {}, {}
        for k in self.ks:
            self.kth[k], self.n_above[k] = kth_thresholds(tanimoto, k)

    def hits(self, i: int, cands: np.ndarray) -> dict:
        """Tie-aware hits@k (k * recall@k) of query ``i`` for distinct candidate rows."""
        s = self.sim[i, cands]
        return {k: round(recall_at_k(s, self.kth[k][i], self.n_above[k][i], k) * k) for k in self.ks}

    def hits_by_budget(self, i: int, order: np.ndarray) -> dict:
        """Hits@k of the first B rows of ``order``, for every B in 0..len(order)."""
        s = self.sim[i, order]
        out = {}
        for k in self.ks:
            above = np.concatenate(([0], np.cumsum(s > self.kth[k][i])))
            tied = np.concatenate(([0], np.cumsum(s == self.kth[k][i])))
            out[k] = above + np.minimum(tied, k - int(self.n_above[k][i]))
        return out


def recall_summary(hits: dict, counts) -> dict:
    """Mean recall@k in percent and candidate-count statistics."""
    return {"candidates": count_stats(counts),
            **{f"recall@{k}": round(100.0 * float(np.mean(h)) / k, 2) for k, h in hits.items()}}


def evaluate_som(ret: Retrieval, ref_units, qry_units, radii, H: int, W: int):
    """Per-radius SOM hits and candidate counts of every query."""
    members = cell_members(np.asarray(ref_units), H * W)
    out = {}
    for r in radii:
        counts = np.empty(len(qry_units), dtype=np.int64)
        hits = {k: np.empty(len(qry_units), dtype=np.int64) for k in ret.ks}
        for i, u in enumerate(qry_units):
            cands = som_candidates(int(u), r, members, H, W)
            counts[i] = len(cands)
            for k, h in ret.hits(i, cands).items():
                hits[k][i] = h
        out[r] = {"counts": counts, "hits": hits}
    return out


def projection_orders(Z_ref: np.ndarray, Z_qry: np.ndarray):
    return [rank_2d(Z_ref, z) for z in Z_qry]


def evaluate_budgets(ret: Retrieval, orders, budgets_by_key: dict):
    """Hits of the 2D-nearest candidates for per-query budgets.

    ``budgets_by_key`` maps a key (e.g. a SOM seed and radius) to the budget
    of every query; the result maps it to ``{"counts", "hits"}``.
    """
    prefix = [ret.hits_by_budget(i, o) for i, o in enumerate(orders)]
    out = {}
    for key, budgets in budgets_by_key.items():
        b = np.asarray(budgets, dtype=np.int64)
        out[key] = {"counts": b,
                    "hits": {k: np.array([prefix[i][k][b[i]] for i in range(len(b))]) for k in ret.ks}}
    return out


def fixed_budget_curve(ret: Retrieval, orders, budgets) -> dict:
    """Mean recall@k (percent) of the B nearest 2D candidates for fixed budgets B."""
    prefix = [ret.hits_by_budget(i, o) for i, o in enumerate(orders)]
    return {f"recall@{k}": [round(100.0 * float(np.mean([p[k][b] for p in prefix])) / k, 2) for b in budgets]
            for k in ret.ks}
