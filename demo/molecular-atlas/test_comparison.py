"""Tests of the budget-matched comparison (comparison.py)."""

import itertools

import numpy as np
import pytest

import comparison as cmp
from retrieval_metrics import kth_thresholds, recall_at_k


def brute_torus(u, r, H, W):
    y, x = divmod(u, W)
    out = []
    for v in range(H * W):
        vy, vx = divmod(v, W)
        dy, dx = abs(vy - y), abs(vx - x)
        if max(min(dy, H - dy), min(dx, W - dx)) <= r:
            out.append(v)
    return out


@pytest.mark.parametrize("H,W", [(12, 15), (3, 4), (1, 5), (2, 2)])
def test_torus_cells_match_toroidal_chebyshev_distance(H, W):
    for u in range(H * W):
        for r in range(0, max(H, W) + 2):
            cells = cmp.torus_cells(u, r, H, W)
            assert cells.tolist() == brute_torus(u, r, H, W)
            assert len(set(cells.tolist())) == len(cells) == min(2 * r + 1, H) * min(2 * r + 1, W)


def test_torus_cells_wrap_at_the_corner():
    cells = {divmod(int(c), 15) for c in cmp.torus_cells(0, 1, 12, 15)}
    assert cells == {(y, x) for y in (11, 0, 1) for x in (14, 0, 1)}


def test_torus_cells_reject_negative_radius():
    with pytest.raises(ValueError):
        cmp.torus_cells(0, -1, 3, 3)


def test_som_candidates_count_each_cell_once_and_exclude_self():
    H, W = 2, 3
    ref_units = np.array([0, 0, 1, 2, 3, 4, 5, 5, 5])
    members = cmp.cell_members(ref_units, H * W)
    # radius 2 on a 2 x 3 torus covers every cell once (no duplicated rows)
    c = cmp.som_candidates(0, 2, members, H, W)
    assert c.tolist() == list(range(len(ref_units)))
    c = cmp.som_candidates(0, 2, members, H, W, exclude=1)
    assert 1 not in c.tolist() and len(c) == len(ref_units) - 1
    assert cmp.som_candidates(5, 0, members, H, W).tolist() == [6, 7, 8]


def test_rank_2d_breaks_distance_ties_by_reference_order():
    Z = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, 0.5], [2.0, 0.0]])
    order = cmp.rank_2d(Z, np.array([0.0, 0.0]))
    assert order.tolist() == [3, 0, 1, 2, 4]
    assert cmp.rank_2d(Z, Z[0], exclude=0).tolist()[0] != 0
    assert cmp.nearest_2d(Z, np.array([0.0, 0.0]), 2).tolist() == [3, 0]
    assert cmp.nearest_2d(Z, np.array([0.0, 0.0]), 0).tolist() == []


def random_problem(seed, n_ref=40, n_qry=12, levels=6):
    g = np.random.default_rng(seed)
    # few distinct values: many ties at the k-th similarity
    sims = g.integers(0, levels, size=(n_qry, n_ref)) / levels
    Z_ref = np.round(g.normal(size=(n_ref, 2)), 1)   # rounded: distance ties too
    Z_qry = np.round(g.normal(size=(n_qry, 2)), 1)
    return sims, Z_ref, Z_qry


@pytest.mark.parametrize("seed", range(5))
def test_hits_by_budget_agree_with_recall_at_k(seed):
    sims, Z_ref, Z_qry = random_problem(seed)
    ret = cmp.Retrieval(sims, ks=(1, 5, 10))
    for i, order in enumerate(cmp.projection_orders(Z_ref, Z_qry)):
        prefix = ret.hits_by_budget(i, order)
        for k in ret.ks:
            kth, n_above = kth_thresholds(sims[i:i + 1], k)
            for b in range(len(order) + 1):
                expect = recall_at_k(sims[i, order[:b]], kth[0], n_above[0], k) * k
                assert prefix[k][b] == pytest.approx(expect)


@pytest.mark.parametrize("seed", range(5))
def test_budget_matching_gives_each_query_the_som_count(seed):
    sims, Z_ref, Z_qry = random_problem(seed)
    H, W = 3, 4
    g = np.random.default_rng(100 + seed)
    ref_units = g.integers(0, H * W, size=Z_ref.shape[0])
    qry_units = g.integers(0, H * W, size=Z_qry.shape[0])
    ret = cmp.Retrieval(sims, ks=(1, 5))
    som = cmp.evaluate_som(ret, ref_units, qry_units, (0, 1), H, W)
    members = cmp.cell_members(ref_units, H * W)
    orders = cmp.projection_orders(Z_ref, Z_qry)
    matched = cmp.evaluate_budgets(ret, orders, {r: som[r]["counts"] for r in (0, 1)})
    for r in (0, 1):
        for i, u in enumerate(qry_units):
            som_c = cmp.som_candidates(int(u), r, members, H, W)
            assert som[r]["counts"][i] == len(som_c)
            assert matched[r]["counts"][i] == len(som_c)
            near = cmp.nearest_2d(Z_ref, Z_qry[i], len(som_c))
            assert len(near) == len(som_c)
            for k in ret.ks:
                assert som[r]["hits"][k][i] == ret.hits(i, som_c)[k]
                assert matched[r]["hits"][k][i] == ret.hits(i, near)[k]


def test_fixed_budget_curve_reaches_full_recall_with_every_reference():
    sims, Z_ref, Z_qry = random_problem(0)
    ret = cmp.Retrieval(sims, ks=(1, 5))
    curve = cmp.fixed_budget_curve(ret, cmp.projection_orders(Z_ref, Z_qry), (0, 3, Z_ref.shape[0]))
    for k in ret.ks:
        assert curve[f"recall@{k}"][0] == 0.0
        assert curve[f"recall@{k}"][-1] == 100.0


def test_a_tied_candidate_does_not_replace_a_missed_better_one():
    # references 0 and 1 are the two nearest; 2 and 3 tie with neither
    sims = np.array([[0.9, 0.5, 0.5, 0.1]])
    ret = cmp.Retrieval(sims, ks=(1, 2))
    assert ret.hits(0, np.array([1, 2])) == {1: 0, 2: 1}
    # with 1 and 2 tied for the 2nd place, either completes the top 2
    sims = np.array([[0.9, 0.5, 0.5, 0.1]])
    assert ret.hits(0, np.array([0, 2])) == {1: 1, 2: 2}


def test_count_stats():
    s = cmp.count_stats([1, 2, 3, 4, 100])
    assert (s["min"], s["max"], s["median"]) == (1, 100, 3.0)
    assert s["mean"] == 22.0
    assert list(itertools.islice(s, 3)) == ["mean", "median", "std"]
