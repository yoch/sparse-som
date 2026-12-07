"""Tests of the page data (atlas_page.py): neighbor lists and export coherence."""

import json

import numpy as np
import pytest

import atlas_page
import comparison as cmp
from retrieval_metrics import kth_thresholds

KS = (1, 2, 3)


def test_neighbor_lists_hold_the_tie_group_and_levels():
    sims = np.array([[0.9, 0.5, 0.5, 0.5, 0.1],
                     [0.2, 0.2, 0.7, 0.2, 0.2]])
    lists = atlas_page.neighbor_lists(sims, KS)
    a, b = lists
    assert a["idx"] == [0, 1, 2, 3] and a["lvl"] == [0, 1, 1, 1] and a["kl"] == [0, 1, 1]
    assert b["idx"] == [2, 0, 1, 3, 4] and b["lvl"] == [0, 1, 1, 1, 1] and b["kl"] == [0, 1, 1]


def test_neighbor_lists_exclude_the_molecule_itself():
    g = np.random.default_rng(0)
    S = g.integers(0, 5, size=(12, 12)) / 5.0
    S = (S + S.T) / 2
    np.fill_diagonal(S, 1.0)
    for i, x in enumerate(atlas_page.neighbor_lists(S, KS, exclude_diagonal=True)):
        assert i not in x["idx"]
        masked = S[i].copy()
        masked[i] = -1
        kth, _ = kth_thresholds(masked[None, :], max(KS))
        assert sorted(x["idx"]) == np.flatnonzero(masked >= kth[0]).tolist()


def synthetic(seed=0, n_ref=60, n_qry=15, H=3, W=4):
    """A payload built the way build_atlas.py builds it, from random data."""
    g = np.random.default_rng(seed)
    sims_q = g.integers(0, 6, size=(n_qry, n_ref)) / 6.0
    sims_r = g.integers(0, 6, size=(n_ref, n_ref)) / 6.0
    ref_units = g.integers(0, H * W, size=n_ref)
    qry_units = g.integers(0, H * W, size=n_qry)
    Z = {key: (np.round(g.normal(size=(n_ref, 2)), 2), np.round(g.normal(size=(n_qry, 2)), 2)) for key in ("pca", "umap15")}
    ret = cmp.Retrieval(sims_q, KS)
    radii = (0, 1)
    som = cmp.evaluate_som(ret, ref_units, qry_units, radii, H, W)
    budgets = {r: som[r]["counts"] for r in radii}
    check = {"som": {str(r): [som[r]["hits"][k].tolist() for k in KS] for r in radii}}
    views = [{"key": "som", "label": "SOM", "short": "SOM"}]
    for key, (zr, zq) in Z.items():
        ev = cmp.evaluate_budgets(ret, cmp.projection_orders(zr, zq), budgets)
        check[key] = {str(r): [ev[r]["hits"][k].tolist() for k in KS] for r in radii}
        views.append({"key": key, "label": key, "short": key, "xy": np.concatenate([zr, zq]).ravel().tolist()})
    n = n_ref + n_qry
    mols = {"id": [f"ID{i}" for i in range(n)], "name": [f"m{i}" for i in range(n)], "phase": [4] * n,
            "mw": [300.0] * n, "logp": [1.0] * n, "n_bits": [40] * n, "query": [0] * n_ref + [1] * n_qry}
    nbrs = atlas_page.neighbor_lists(sims_r, KS, exclude_diagonal=True) + atlas_page.neighbor_lists(sims_q, KS)
    return atlas_page.build_payload(
        meta={}, grid={"height": H, "width": W}, ks=KS, radii=radii, mols=mols,
        som_units=np.concatenate([ref_units, qry_units]), umat=np.zeros(H * W), views=views, nbrs=nbrs,
        check=check, results={})


@pytest.mark.parametrize("seed", range(4))
def test_page_rules_on_exported_data_reproduce_the_evaluation(seed):
    p = synthetic(seed)
    assert atlas_page.verify_payload(p) == 0
    # the exported JSON round-trips to the same numbers
    assert atlas_page.verify_payload(json.loads(json.dumps(p))) == 0


def test_verify_payload_detects_misaligned_projections():
    p = synthetic(1)
    xy = np.asarray(p["views"][1]["xy"]).reshape(-1, 2)
    n_ref = p["n_ref"]
    xy[:n_ref] = xy[:n_ref][::-1]          # references of one view in another order
    p["views"][1]["xy"] = xy.ravel().tolist()
    assert atlas_page.verify_payload(p) > 0


def test_reference_inspection_leaves_the_molecule_out():
    p = synthetic(2)
    for i in range(p["n_ref"]):
        for key in ("som", "pca", "umap15"):
            c = atlas_page.payload_candidates(p, key, i, 1)
            assert i not in c.tolist()
        som = atlas_page.payload_candidates(p, "som", i, 1)
        assert len(atlas_page.payload_candidates(p, "pca", i, 1)) == len(som)


def test_build_payload_rejects_coordinates_of_another_size():
    p = synthetic(3)
    views = p["views"]
    views[1]["xy"] = views[1]["xy"][:-2]
    with pytest.raises(ValueError):
        atlas_page.build_payload(meta={}, grid=p["grid"], ks=KS, radii=p["radii"], mols=p["mols"],
                                 som_units=p["som_unit"], umat=p["umat"], views=views,
                                 nbrs=[{"idx": [], "sim": [], "lvl": [], "kl": []}] * len(p["som_unit"]),
                                 check={}, results={})


def test_html_embeds_the_payload_without_closing_the_script():
    p = synthetic(0)
    p["mols"]["name"][0] = "</script><b>x"
    html = atlas_page.build_html(p)
    assert html.count("</script>") == 1
    start = html.index("const A = ") + len("const A = ")
    end = html.index(";\nconst M = A.mols")
    assert json.loads(html[start:end].replace("<\\/", "</"))["mols"]["name"][0] == "</script><b>x"
