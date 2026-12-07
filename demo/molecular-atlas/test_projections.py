"""Tests of the PCA-2D and UMAP-2D projections (projections.py).

The UMAP test is a bounded smoke test (a few hundred synthetic fingerprints,
few epochs); the full multi-seed protocol only runs in build_atlas.py.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

import projections

HERE = Path(__file__).resolve().parent


def fingerprints(n, d=256, seed=0, p=0.06):
    g = np.random.default_rng(seed)
    X = g.random((n, d)) < p
    X[np.arange(n), g.integers(0, d, size=n)] = True   # no empty row
    return X


def test_pca_learns_from_the_references_only():
    X_ref = fingerprints(80, seed=1)
    mu, axes = projections.fit_pca(X_ref)
    assert np.allclose(mu, X_ref.mean(axis=0))
    assert np.allclose(axes @ axes.T, np.eye(2))
    # the queries are mapped with the reference mean and axes, whatever they are
    for qseed in (2, 3):
        X_qry = fingerprints(20, seed=qseed)
        Z = projections.pca_transform(X_qry, mu, axes)
        assert np.allclose(Z, (X_qry - mu) @ axes.T)
    # sign convention: the largest loading of each axis is positive
    for a in axes:
        assert a[np.argmax(np.abs(a))] > 0


def test_pca_sign_convention_makes_axes_unique():
    X_ref = fingerprints(60, seed=4).astype(np.float64)
    mu, axes = projections.fit_pca(X_ref)
    mu2, axes2 = projections.fit_pca(X_ref[::-1])     # same set, another order
    assert np.allclose(axes, axes2) and np.allclose(mu, mu2)


def test_umap_smoke_fits_references_only():
    pytest.importorskip("umap")
    X_ref = fingerprints(150, seed=5)
    kw = dict(n_neighbors=8, seed=0, n_epochs=30)
    Z_ref, Z_q1 = projections.fit_umap(X_ref, fingerprints(30, seed=6), **kw)
    Z_ref2, Z_q2 = projections.fit_umap(X_ref, fingerprints(30, seed=7), **kw)
    assert Z_ref.shape == (150, 2) and Z_q1.shape == (30, 2)
    assert np.isfinite(Z_ref).all() and np.isfinite(Z_q1).all()
    # other queries leave the reference embedding unchanged: they take no part in the fit
    assert np.array_equal(Z_ref, Z_ref2)
    # a query equal to a reference lands near it
    Z_ref3, Z_same = projections.fit_umap(X_ref, X_ref[:5], **kw)
    spread = np.ptp(Z_ref3, axis=0).max()
    assert np.max(np.linalg.norm(Z_same - Z_ref3[:5], axis=1)) < 0.25 * spread


def test_umap_uses_the_jaccard_distance():
    assert projections.UMAP_FIXED["metric"] == "jaccard"
    pytest.importorskip("umap")
    m = projections.make_umap(15, 42)
    assert (m.metric, m.n_neighbors, m.min_dist, m.random_state) == ("jaccard", 15, 0.1, 42)


def test_pca_worker_reports_its_cost(tmp_path):
    X_ref = sp.csr_matrix(fingerprints(50, seed=8).astype(np.float32))
    X_qry = sp.csr_matrix(fingerprints(10, seed=9).astype(np.float32))
    inp, out = tmp_path / "in.npz", tmp_path / "out.npz"
    projections.save_inputs(inp, X_ref, X_qry)
    proc = subprocess.run([sys.executable, str(HERE / "projections.py"), "worker", "pca", str(inp), str(out)],
                          capture_output=True, text=True, check=True)
    cost = json.loads(proc.stdout.strip().splitlines()[-1])
    assert cost["method"] == "pca" and cost["fit_s"] >= 0 and cost["transform_s"] >= 0
    with np.load(out) as d:
        mu, axes = projections.fit_pca(X_ref.toarray())
        assert np.allclose(d["Z_qry"], projections.pca_transform(X_qry.toarray(), mu, axes))
        assert d["Z_ref"].shape == (50, 2)
