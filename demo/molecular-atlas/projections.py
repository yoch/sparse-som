#!/usr/bin/env python3
"""PCA-2D and UMAP-2D projections of the atlas fingerprints, and their cost probe.

Both projections learn from the reference molecules only; the held-out
queries are only mapped afterwards (PCA: the reference mean and axes;
UMAP: ``transform``). Their properties are never used.

``python projections.py worker METHOD IN.npz OUT.npz [--n-neighbors N] [--seed S]``
runs one fit and projection in a fresh process, so that its time and memory
are measured alone; ``build_atlas.py`` starts one per configuration. The
reported memory is the peak resident set size of that whole Python process
(interpreter, libraries, data and the method), sampled after the imports and
the warm-up, then at the end.
"""

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

UMAP_FIXED = {"n_components": 2, "min_dist": 0.1, "metric": "jaccard", "compatibility_layout": True}
WARMUP_ROWS = (150, 50)


def fit_pca(X_ref: np.ndarray):
    """Mean and first two principal axes of the references (exact SVD).

    The sign of each axis is fixed so that its largest-magnitude loading is
    positive, which makes the picture independent of the LAPACK build.
    """
    X = np.asarray(X_ref, dtype=np.float64)
    mu = X.mean(axis=0)
    _, _, vt = np.linalg.svd(X - mu, full_matrices=False)
    axes = vt[:2].copy()
    for a in axes:
        if a[np.argmax(np.abs(a))] < 0:
            a *= -1.0
    return mu, axes


def pca_transform(X: np.ndarray, mu: np.ndarray, axes: np.ndarray) -> np.ndarray:
    return (np.asarray(X, dtype=np.float64) - mu) @ axes.T


def make_umap(n_neighbors: int, seed: int, **overrides):
    import umap
    params = {**UMAP_FIXED, "n_neighbors": n_neighbors, "random_state": seed, **overrides}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return umap.UMAP(**params)


def fit_umap(X_ref: np.ndarray, X_qry: np.ndarray, n_neighbors: int, seed: int, **overrides):
    """UMAP embedding of the references, then ``transform`` of the queries."""
    model = make_umap(n_neighbors, seed, **overrides)
    with warnings.catch_warnings():
        # jaccard has no gradient (no inverse_transform); a seed forces n_jobs=1
        warnings.simplefilter("ignore")
        model.fit(X_ref)
        Z_qry = model.transform(X_qry)
    return np.asarray(model.embedding_, dtype=np.float64), np.asarray(Z_qry, dtype=np.float64)


def peak_rss_mib():
    """Peak resident set size of this process in MiB (Linux and macOS), else None."""
    try:
        import resource
    except ImportError:
        return None
    scale = 1024.0 if sys.platform.startswith("linux") else 1024.0 * 1024.0 if sys.platform == "darwin" else None
    return None if scale is None else resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale


def save_inputs(path: Path, X_ref, X_qry, codebook=None):
    """Binary fingerprints (CSR parts) and, for the SOM, its codebook."""
    arrays = {}
    for name, X in (("ref", X_ref), ("qry", X_qry)):
        arrays[f"{name}_indices"] = X.indices
        arrays[f"{name}_indptr"] = X.indptr
        arrays[f"{name}_shape"] = np.array(X.shape)
    if codebook is not None:
        arrays["codebook"] = codebook
    np.savez(path, **arrays)


def _load_csr(d, name):
    import scipy.sparse as sp
    ind, ptr = d[f"{name}_indices"], d[f"{name}_indptr"]
    return sp.csr_matrix((np.ones(len(ind), dtype=np.float32), ind, ptr), shape=tuple(d[f"{name}_shape"]))


def worker(method: str, inp: Path, out: Path, n_neighbors: int, seed: int):
    t_start = time.perf_counter()
    cost = {"method": method}
    if method == "umap":
        import umap  # noqa: F401
    if method == "som":
        from sparse_som import FrozenProjector, topology
    cost["import_s"] = round(time.perf_counter() - t_start, 3)

    d = np.load(inp)
    X_ref, X_qry = _load_csr(d, "ref"), _load_csr(d, "qry")
    if method == "umap":
        # first call: numba compiles (or loads from its cache) what UMAP and
        # pynndescent need; timed apart from the fit on the atlas data
        g = np.random.default_rng(0)
        warm = g.random((sum(WARMUP_ROWS), X_ref.shape[1])) < 0.05
        t = time.perf_counter()
        fit_umap(warm[:WARMUP_ROWS[0]], warm[WARMUP_ROWS[0]:], 15, 0)
        cost["warmup_s"] = round(time.perf_counter() - t, 3)
        Xr, Xq = X_ref.toarray().astype(bool), X_qry.toarray().astype(bool)
    elif method == "pca":
        Xr, Xq = X_ref.toarray(), X_qry.toarray()
    cost["rss_before_fit_mib"] = round(peak_rss_mib() or 0, 1) or None

    if method == "pca":
        t = time.perf_counter()
        mu, axes = fit_pca(Xr)
        Z_ref = pca_transform(Xr, mu, axes)
        cost["fit_s"] = round(time.perf_counter() - t, 3)
        t = time.perf_counter()
        Z_qry = pca_transform(Xq, mu, axes)
        cost["transform_s"] = round(time.perf_counter() - t, 4)
        result = {"Z_ref": Z_ref, "Z_qry": Z_qry}
    elif method == "umap":
        model = make_umap(n_neighbors, seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t = time.perf_counter()
            model.fit(Xr)
            cost["fit_s"] = round(time.perf_counter() - t, 3)
            t = time.perf_counter()
            Z_qry = model.transform(Xq)
            cost["transform_s"] = round(time.perf_counter() - t, 3)
        result = {"Z_ref": np.asarray(model.embedding_, dtype=np.float64), "Z_qry": np.asarray(Z_qry, dtype=np.float64)}
    elif method == "som":
        cb = d["codebook"]
        t = time.perf_counter()
        proj = FrozenProjector(cb, topol=topology.RECT, toroidal=True)
        cost["fit_s"] = round(time.perf_counter() - t, 4)   # building the projector, not training
        t = time.perf_counter()
        yx = proj.bmus(X_qry)
        cost["transform_s"] = round(time.perf_counter() - t, 4)
        result = {"qry_units": (yx[:, 0] * cb.shape[1] + yx[:, 1]).astype(np.int64)}
    else:
        raise ValueError(f"unknown method {method!r}")
    cost["peak_rss_mib"] = round(peak_rss_mib() or 0, 1) or None
    cost["total_s"] = round(time.perf_counter() - t_start, 3)
    np.savez(out, **result)
    print(json.dumps(cost))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("worker")
    w.add_argument("method", choices=("pca", "umap", "som"))
    w.add_argument("inp", type=Path)
    w.add_argument("out", type=Path)
    w.add_argument("--n-neighbors", type=int, default=15)
    w.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    worker(a.method, a.inp, a.out, a.n_neighbors, a.seed)


if __name__ == "__main__":
    main()
