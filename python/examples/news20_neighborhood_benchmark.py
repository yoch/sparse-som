#!/usr/bin/env python3
"""
Benchmark how much class information survives in neighboring news20 cells (#28).

Measures the browsing value of a 2D SOM grid separately from winning-prototype
classification on ``datasets/news20.scale`` (15,935 documents, 62,061 features,
20 classes, L2-normalized LIBSVM 1-based format).

Protocol:
  1. Stratified 80/20 split (default baseline seed=42: 12,748 train / 3,187 test).
  2. Paired initializations: K = H * W distinct training documents sampled
     without replacement (default seeds 11, 22, 33), fed identically to:
       - BSom (planar RECT)
       - BSom (toroidal RECT, wrap-around edges)
       - KMeans (Lloyd, max_iter=epochs)
       - MiniBatchKMeans (batch_size=1024, max_iter=epochs)
     BSom uses the default linear radius schedule, from half the smallest map
     side (r0 = min(H, W) / 2) at the first epoch down to rN = 0.5 at the last.
  3. Training labels calibrate each cell (per-class document counts).
  4. Held-out evaluation:
       - Winning cell alone (majority label of the winning cell)
       - Neighbor-only (winner masked):
           * BSom: edge-sharing grid neighbors (<= 4 planar, exactly 4 toroidal)
           * Shuffled control: random grid placements of the same BSom cells
           * KMeans / MiniBatchKMeans: m nearest non-winning centroids of the
             winning centroid, m = 1..6
     Two votes are reported:
       - document vote: summed training label counts across the neighbor cells;
       - cell vote: each occupied neighbor cell votes once for its majority
         class. With 4 neighbors this vote is often tied; ties are broken by
         the document counts of the tied classes, and the tie rate is reported.
     A query whose neighbors hold no training document counts as an error.
  5. Candidate-matched comparison: for each run, the K-means neighborhoods
     whose mean candidate count brackets that of the BSom neighborhood
     (m_lo: the largest m with fewer or as many candidates, m_hi: the smallest
     m with as many or more) are compared with BSom on the same split and
     initialization, and the number of runs BSom wins is reported.
  6. Extensions: multiple stratified splits (seeds 42, 43, 44) and map sizes
     (6x6, 8x8, 12x12).

The benchmark needs sparse_som 0.7.0 or later: the 0.6.2 release on PyPI is
too old (its BSom has no ``seed`` or ``toroidal`` argument). Install the engine
of this checkout, or ``pip install "sparse-som>=0.7"``. From the repository
root:

    python3 -m pip install ./python scikit-learn
    python3 python/examples/news20_neighborhood_benchmark.py
    python3 python/examples/news20_neighborhood_benchmark.py --quick
    python3 python/examples/news20_neighborhood_benchmark.py --json results.json

The JSON output records where sparse_som was imported from and, when pip can
tell, the commit it was built from (see engine_provenance).
"""

import argparse
import base64
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import scipy
import scipy.sparse as sp
import sklearn
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.datasets import load_svmlight_file
from sklearn.model_selection import StratifiedShuffleSplit

import sparse_som
from sparse_som import BSom, topology

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = REPO_ROOT / "datasets" / "news20.scale"
KM_MS = (1, 2, 3, 4, 5, 6)
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def peak_rss_mib(platform_name=None, getrusage=None):
    """Peak resident set size of this whole process in MiB, or None.

    ``ru_maxrss`` is in KiB on Linux and in bytes on macOS. Other platforms
    (Windows has no ``resource`` module) give None rather than a guess.
    The arguments only serve the tests.
    """
    platform_name = sys.platform if platform_name is None else platform_name
    if platform_name.startswith("linux"):
        scale = 1024.0
    elif platform_name == "darwin":
        scale = 1024.0 * 1024.0
    else:
        return None
    if getrusage is None:
        try:
            import resource
        except ImportError:
            return None
        getrusage = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # noqa: E731
    try:
        return getrusage() / scale
    except (OSError, ValueError):
        return None


def check_engine():
    """Fail early with an explanation when sparse_som is too old for this benchmark."""
    # a compiled class has no inspectable signature: build a 1x1 map instead
    try:
        BSom(1, 1, 1, seed=0, toroidal=True)
    except TypeError as e:
        sys.exit(f"sparse_som {sparse_som.__version__} from {sparse_som.__file__} is too old "
                 f"for this benchmark (BSom needs seed and toroidal: {e}). Install sparse-som 0.7.0 or "
                 f"later, or the engine of this checkout: python3 -m pip install {REPO_ROOT / 'python'}")


def git_revision(path: Path):
    """Commit of the checkout holding ``path``, with a dirty flag, or None."""
    try:
        rev = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        if rev.returncode != 0:
            return None
        dirty = subprocess.run(["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=10)
        return {"commit": rev.stdout.strip(), "dirty": bool(dirty.stdout.strip())}
    except (OSError, subprocess.SubprocessError):
        return None


def _recorded_hash_matches(recorded, real: Path) -> bool:
    """Whether ``real`` has the hash that the distribution's RECORD lists for it."""
    if recorded.hash is None:
        return False
    digest = hashlib.new(recorded.hash.mode, real.read_bytes()).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode() == recorded.hash.value


def engine_provenance():
    """Where the imported sparse_som comes from, as far as it can be established.

    pip records the commit of a VCS install (``pip install
    "git+https://github.com/yoch/sparse-som@<commit>#subdirectory=python"``)
    in direct_url.json. That record only describes the imported engine when
    its distribution lists the imported package and native extension files,
    with the same hashes: a copy or an in-place build placed before the
    installation on sys.path would otherwise inherit its commit. A local
    install (``pip install ./python``) records only a path, so its commit
    stays unknown. The script's own commit says nothing about the engine.

    ``commit`` is set only when that association holds; ``commit_status``
    says why it is null otherwise.
    """
    import sparse_som.som as extension
    pkg = Path(sparse_som.__file__).resolve()
    ext = Path(extension.__file__).resolve()
    info = {"package_file": str(pkg), "extension_file": str(ext), "version": sparse_som.__version__,
            "distribution": None, "install_url": None, "commit": None, "commit_status": None}

    found = {}
    for dist in metadata.distributions(name="sparse_som"):
        recorded = {Path(f.locate()).resolve(): f for f in (dist.files or ())}
        if pkg in recorded and ext in recorded:
            found[str(Path(dist.locate_file("")).resolve())] = (dist, recorded[pkg], recorded[ext])
    if not found:
        info["commit_status"] = ("unknown: no installed sparse_som distribution lists the imported files "
                                 "(a copy, an in-place build or a directory on PYTHONPATH)")
        return info
    if len(found) > 1:
        info["commit_status"] = "unknown: several distributions list the imported files"
        return info
    (location, (dist, rec_pkg, rec_ext)), = found.items()
    info["distribution"] = location
    if not (_recorded_hash_matches(rec_pkg, pkg) and _recorded_hash_matches(rec_ext, ext)):
        info["commit_status"] = "unknown: the imported files differ from those the distribution recorded"
        return info
    direct = dist.read_text("direct_url.json")
    if not direct:
        info["commit_status"] = "unknown: no direct_url.json (installed from an index or a wheel file)"
        return info
    d = json.loads(direct)
    info["install_url"] = d.get("url")
    info["commit"] = d.get("vcs_info", {}).get("commit_id")
    info["commit_status"] = ("recorded by pip for a VCS install of these files" if info["commit"]
                             else "unknown: local or archive install, pip records no commit")
    return info


def thread_settings():
    settings = {v: os.environ.get(v, "unset") for v in THREAD_VARS}
    try:
        from threadpoolctl import threadpool_info
        settings["threadpools"] = [
            {k: p.get(k) for k in ("user_api", "internal_api", "num_threads", "version")}
            for p in threadpool_info()
        ]
    except ImportError:
        settings["threadpools"] = None
    return settings


def load_news20(path: Path):
    """Load datasets/news20.scale (1-based LIBSVM) as canonical float32 CSR."""
    X, y = load_svmlight_file(str(path), zero_based=False, dtype=np.float32)
    X = X.tocsr()
    X.sort_indices()
    X.sum_duplicates()
    # Map labels 1..20 -> 0..19
    classes, y_idx = np.unique(y.astype(np.int32), return_inverse=True)
    return X, y_idx.astype(np.int32), classes


def sample_paired_init(X_train: sp.csr_matrix, n_units: int, seed: int) -> np.ndarray:
    """Sample n_units distinct training rows without replacement as float32 dense array."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(X_train.shape[0], size=n_units, replace=False)
    return X_train[idx].toarray().astype(np.float32)


def edge_neighbors_rect(H: int, W: int, toroidal: bool):
    """Return list of edge-sharing (4-neighbor) unit indices for each unit u."""
    nbrs = []
    for y in range(H):
        for x in range(W):
            lst = []
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                if toroidal:
                    ny, nx = (y + dy) % H, (x + dx) % W
                    if (ny, nx) != (y, x):
                        lst.append(ny * W + nx)
                else:
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < H and 0 <= nx < W:
                        lst.append(ny * W + nx)
            nbrs.append(lst)
    return nbrs


def cell_label_stats(train_units: np.ndarray, y_train: np.ndarray, n_units: int, n_classes: int):
    """Per-unit class histograms (n_units, n_classes), doc counts, and majority label.

    A tie for a cell's majority goes to the lowest class index.
    """
    counts = np.zeros((n_units, n_classes), dtype=np.int32)
    np.add.at(counts, (train_units, y_train), 1)
    cell_docs = counts.sum(axis=1)
    maj = np.where(cell_docs > 0, np.argmax(counts, axis=1), -1)
    return counts, cell_docs, maj


def eval_winner(test_units: np.ndarray, y_test: np.ndarray, maj: np.ndarray) -> float:
    pred = maj[test_units]
    return float(np.mean(pred == y_test))


def neighbor_votes(nbrs, counts: np.ndarray, maj: np.ndarray, n_classes: int):
    """Document and cell votes of the neighbor cells ``nbrs``.

    Returns (doc_pred, doc_tied, cell_pred, cell_tied); predictions are -1 when
    the neighbors hold no training document. The document vote breaks ties by
    the lowest class index; the cell vote breaks ties by the document counts
    of the tied classes, then by the lowest class index.
    """
    doc_votes = counts[nbrs].sum(axis=0)
    if doc_votes.max() == 0:
        return -1, False, -1, False
    doc_pred = int(np.argmax(doc_votes))
    doc_tied = int(np.count_nonzero(doc_votes == doc_votes[doc_pred])) > 1

    lbls = maj[nbrs]
    cell_votes = np.bincount(lbls[lbls >= 0], minlength=n_classes)
    top = np.flatnonzero(cell_votes == cell_votes.max())
    cell_tied = len(top) > 1
    cell_pred = int(top[np.argmax(doc_votes[top])]) if cell_tied else int(top[0])
    return doc_pred, doc_tied, cell_pred, cell_tied


def eval_neighbors(neighbor_lists, y_test: np.ndarray,
                   counts: np.ndarray, cell_docs: np.ndarray, maj: np.ndarray,
                   n_classes: int):
    """Evaluate winner-masked neighbor voting (both doc-weighted and cell-unweighted)."""
    n_test = len(y_test)
    doc_correct = cell_correct = doc_ties = cell_ties = 0
    cand_docs = np.empty(n_test, dtype=np.int64)

    for i in range(n_test):
        nbrs = neighbor_lists[i]
        cand_docs[i] = int(cell_docs[nbrs].sum()) if len(nbrs) else 0
        if cand_docs[i] == 0:
            continue
        doc_pred, doc_tied, cell_pred, cell_tied = neighbor_votes(nbrs, counts, maj, n_classes)
        doc_correct += int(doc_pred == y_test[i])
        cell_correct += int(cell_pred == y_test[i])
        doc_ties += doc_tied
        cell_ties += cell_tied

    return {
        "doc_vote_acc": 100.0 * doc_correct / n_test,
        "cell_vote_acc": 100.0 * cell_correct / n_test,
        "doc_tie_pct": 100.0 * doc_ties / n_test,
        "cell_tie_pct": 100.0 * cell_ties / n_test,
        "mean_cands": float(np.mean(cand_docs)),
        "median_cands": float(np.median(cand_docs)),
    }


def eval_shuffled_grid(test_units: np.ndarray, y_test: np.ndarray,
                       counts: np.ndarray, cell_docs: np.ndarray, maj: np.ndarray,
                       nbr_map, n_units: int, n_classes: int,
                       n_shuffles: int = 100, seed: int = 0):
    """Average winner-masked neighbor accuracy over n_shuffles random grid placements."""
    rng = np.random.default_rng(seed)
    doc_accs = np.empty(n_shuffles, dtype=np.float64)
    cell_accs = np.empty(n_shuffles, dtype=np.float64)
    cands = np.empty(n_shuffles, dtype=np.float64)

    # For each shuffle, compute the neighbor votes of all n_units once, then
    # index them by the test documents' winning units.
    for r in range(n_shuffles):
        perm = rng.permutation(n_units)        # grid_pos -> cell_id
        inv_perm = np.empty(n_units, dtype=np.int32)
        inv_perm[perm] = np.arange(n_units, dtype=np.int32)

        unit_doc_pred = np.full(n_units, -1, dtype=np.int32)
        unit_cell_pred = np.full(n_units, -1, dtype=np.int32)
        unit_cands = np.zeros(n_units, dtype=np.int64)

        for u in range(n_units):
            nbr_cells = perm[nbr_map[inv_perm[u]]]
            unit_cands[u] = int(cell_docs[nbr_cells].sum())
            unit_doc_pred[u], _, unit_cell_pred[u], _ = neighbor_votes(nbr_cells, counts, maj, n_classes)

        doc_accs[r] = 100.0 * float(np.mean(unit_doc_pred[test_units] == y_test))
        cell_accs[r] = 100.0 * float(np.mean(unit_cell_pred[test_units] == y_test))
        cands[r] = float(np.mean(unit_cands[test_units]))

    return {
        "doc_vote_acc": float(np.mean(doc_accs)),
        "cell_vote_acc": float(np.mean(cell_accs)),
        "mean_cands": float(np.mean(cands)),
    }


def centroid_neighbor_order(centroids: np.ndarray) -> np.ndarray:
    """Return for each centroid u the other centroids sorted by ascending Euclidean distance d(C[u], C[v])."""
    C = centroids.astype(np.float64)
    c2 = np.einsum("ij,ij->i", C, C)
    d2 = c2[:, None] + c2[None, :] - 2.0 * (C @ C.T)
    np.fill_diagonal(d2, np.inf)
    return np.argsort(d2, axis=1, kind="stable")


def bracket(by_m, target: float):
    """K-means m values whose mean candidate counts bracket ``target``."""
    below = [m for m in KM_MS if by_m[m]["mean_cands"] <= target]
    above = [m for m in KM_MS if by_m[m]["mean_cands"] >= target]
    return (max(below) if below else None), (min(above) if above else None)


def run_single_split(X, y, n_classes: int, H: int, W: int, epochs: int,
                     split_seed: int, init_seeds, n_shuffles: int = 100):
    """Run paired BSom (planar + toroidal), KMeans, MiniBatchKMeans on one stratified 80/20 split."""
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=split_seed)
    tr_idx, te_idx = next(sss.split(X, y))
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_te, y_te = X[te_idx], y[te_idx]

    n_units = H * W
    nbr_planar = edge_neighbors_rect(H, W, toroidal=False)
    nbr_toroidal = edge_neighbors_rect(H, W, toroidal=True)

    per_seed = []

    for seed in init_seeds:
        init_cb = sample_paired_init(X_tr, n_units, seed)
        row = {"split_seed": split_seed, "init_seed": seed}

        # 1. BSom planar & toroidal
        for label, toroidal, nbr_map in (
            ("bsom_planar", False, nbr_planar),
            ("bsom_toroidal", True, nbr_toroidal),
        ):
            t0 = time.perf_counter()
            som = BSom(H, W, X.shape[1], topol=topology.RECT, seed=seed, toroidal=toroidal)
            som.codebook = init_cb.reshape(H, W, X.shape[1])
            som.train(X_tr, epochs=epochs, r0=min(H, W) / 2, rN=0.5)
            dt = time.perf_counter() - t0

            tr_b = som.bmus(X_tr)
            te_b = som.bmus(X_te)
            tr_u = tr_b[:, 0] * W + tr_b[:, 1]
            te_u = te_b[:, 0] * W + te_b[:, 1]
            counts, cell_docs, maj = cell_label_stats(tr_u, y_tr, n_units, n_classes)

            win_acc = 100.0 * eval_winner(te_u, y_te, maj)
            nbr_lists = [nbr_map[int(u)] for u in te_u]
            nbr_res = eval_neighbors(nbr_lists, y_te, counts, cell_docs, maj, n_classes)
            shuf_res = eval_shuffled_grid(
                te_u, y_te, counts, cell_docs, maj, nbr_map, n_units, n_classes,
                n_shuffles=n_shuffles, seed=seed * 1000 + split_seed,
            )

            row[label] = {
                "train_s": round(dt, 3),
                "occupied": int(np.sum(cell_docs > 0)),
                "largest_cell_docs": int(cell_docs.max()),
                "win_acc": round(win_acc, 2),
                "nbr_doc_acc": round(nbr_res["doc_vote_acc"], 2),
                "nbr_cell_acc": round(nbr_res["cell_vote_acc"], 2),
                "nbr_doc_tie_pct": round(nbr_res["doc_tie_pct"], 2),
                "nbr_cell_tie_pct": round(nbr_res["cell_tie_pct"], 2),
                "nbr_mean_cands": round(nbr_res["mean_cands"], 1),
                "shuf_doc_acc": round(shuf_res["doc_vote_acc"], 2),
                "shuf_cell_acc": round(shuf_res["cell_vote_acc"], 2),
                "shuf_mean_cands": round(shuf_res["mean_cands"], 1),
            }

        # 2. KMeans & MiniBatchKMeans (paired initialization, up to `epochs` iterations)
        for label, Cls, extra_kw in (
            ("kmeans", KMeans, {"algorithm": "lloyd"}),
            ("minibatch_kmeans", MiniBatchKMeans, {"batch_size": 1024}),
        ):
            t0 = time.perf_counter()
            km = Cls(
                n_clusters=n_units,
                init=init_cb.copy(),
                n_init=1,
                max_iter=epochs,
                random_state=seed,
                **extra_kw,
            )
            km.fit(X_tr)
            dt = time.perf_counter() - t0

            tr_u = km.predict(X_tr)
            te_u = km.predict(X_te)
            c_order = centroid_neighbor_order(km.cluster_centers_)
            counts, cell_docs, maj = cell_label_stats(tr_u, y_tr, n_units, n_classes)
            win_acc = 100.0 * eval_winner(te_u, y_te, maj)

            # m = 1..6 nearest non-winning centroids of the winning centroid (static browsing graph)
            by_m = {}
            for m in KM_MS:
                nbr_lists = [c_order[int(u), :m].tolist() for u in te_u]
                res = eval_neighbors(nbr_lists, y_te, counts, cell_docs, maj, n_classes)
                by_m[m] = {
                    "doc_acc": round(res["doc_vote_acc"], 2),
                    "cell_acc": round(res["cell_vote_acc"], 2),
                    "cell_tie_pct": round(res["cell_tie_pct"], 2),
                    "mean_cands": round(res["mean_cands"], 1),
                }

            # K-means neighborhoods bracketing each BSom neighborhood's candidate count
            matched = {}
            for b in ("bsom_planar", "bsom_toroidal"):
                lo, hi = bracket(by_m, row[b]["nbr_mean_cands"])
                matched[b] = {"m_lo": lo, "m_hi": hi}
                for side, m in (("lo", lo), ("hi", hi)):
                    if m is not None:
                        matched[b][f"{side}_doc_acc"] = by_m[m]["doc_acc"]
                        matched[b][f"{side}_cell_acc"] = by_m[m]["cell_acc"]
                        matched[b][f"{side}_mean_cands"] = by_m[m]["mean_cands"]
            row[label] = {
                "train_s": round(dt, 3),
                "n_iter": int(km.n_iter_),
                "occupied": int(np.sum(cell_docs > 0)),
                "largest_cell_docs": int(cell_docs.max()),
                "win_acc": round(win_acc, 2),
                "nbr4_doc_acc": by_m[4]["doc_acc"],
                "nbr4_cell_acc": by_m[4]["cell_acc"],
                "nbr4_mean_cands": by_m[4]["mean_cands"],
                "matched": matched,
                "by_m": by_m,
            }

        per_seed.append(row)

    return per_seed


def summary(values):
    """Median, min, max and mean of a list of per-run values."""
    v = np.asarray(values, dtype=np.float64)
    return {"med": round(float(np.median(v)), 2), "min": round(float(v.min()), 2),
            "max": round(float(v.max()), 2), "mean": round(float(v.mean()), 2)}


def aggregate_runs(runs):
    """Summarize each method across runs, with paired BSom vs K-means comparisons."""
    agg = {}
    for m in ("bsom_planar", "bsom_toroidal"):
        agg[m] = {"n_runs": len(runs)}
        for k in ("win_acc", "nbr_doc_acc", "nbr_cell_acc", "nbr_cell_tie_pct", "nbr_mean_cands",
                  "shuf_doc_acc", "shuf_cell_acc", "shuf_mean_cands", "train_s"):
            agg[m][k] = summary([r[m][k] for r in runs])
    for m in ("kmeans", "minibatch_kmeans"):
        agg[m] = {"n_runs": len(runs)}
        for k in ("win_acc", "nbr4_doc_acc", "nbr4_cell_acc", "nbr4_mean_cands",
                  "largest_cell_docs", "train_s"):
            agg[m][k] = summary([r[m][k] for r in runs])
        agg[m]["n_iter"] = [r[m]["n_iter"] for r in runs]
        agg[m]["by_m"] = {mm: {k: summary([r[m]["by_m"][mm][k] for r in runs])
                              for k in ("doc_acc", "cell_acc", "mean_cands")} for mm in KM_MS}
        # Paired comparison: for each run, BSom against the K-means neighborhoods that
        # bracket its candidate count, on the same split and initialization.
        agg[m]["paired"] = {}
        for b in ("bsom_planar", "bsom_toroidal"):
            p = {}
            for side in ("lo", "hi"):
                ms = [r[m]["matched"][b][f"m_{side}"] for r in runs]
                ok = [r for r, mm in zip(runs, ms) if mm is not None]
                p[side] = {
                    "m": sorted({mm for mm in ms if mm is not None}),
                    "runs": len(ok),
                    "km_doc_acc": summary([r[m]["matched"][b][f"{side}_doc_acc"] for r in ok]) if ok else None,
                    "km_mean_cands": summary([r[m]["matched"][b][f"{side}_mean_cands"] for r in ok]) if ok else None,
                    "bsom_doc_wins": int(sum(r[b]["nbr_doc_acc"] > r[m]["matched"][b][f"{side}_doc_acc"] for r in ok)),
                    "bsom_cell_wins": int(sum(r[b]["nbr_cell_acc"] > r[m]["matched"][b][f"{side}_cell_acc"] for r in ok)),
                }
            agg[m]["paired"][b] = p
    return agg


def fmt(s, digits=2):
    return f"{s['med']:.{digits}f} [{s['min']:.{digits}f}-{s['max']:.{digits}f}]"


def print_table(title: str, agg: dict):
    print(f"\n=== {title} ===")
    print("median [min-max] over runs")
    print(f"{'Method':<30} {'Win %':>21} {'Nbr doc-vote %':>21} {'Nbr cell-vote %':>21} {'Cands':>8} {'Time(s)':>8}")
    print("-" * 114)
    for label, key in (("BSom planar (<=4 nbrs)", "bsom_planar"), ("BSom toroidal (4 nbrs)", "bsom_toroidal")):
        a = agg[key]
        print(f"{label:<30} {fmt(a['win_acc']):>21} {fmt(a['nbr_doc_acc']):>21} {fmt(a['nbr_cell_acc']):>21} "
              f"{a['nbr_mean_cands']['mean']:8.1f} {a['train_s']['mean']:8.3f}")
        print(f"{'  shuffled grid':<30} {'-':>21} {fmt(a['shuf_doc_acc']):>21} {fmt(a['shuf_cell_acc']):>21} "
              f"{a['shuf_mean_cands']['mean']:8.1f} {'-':>8}")
        print(f"{'  cell-vote ties %':<30} {'':>21} {'':>21} {fmt(a['nbr_cell_tie_pct'], 1):>21}")
    for label, key in (("KMeans (4 nearest)", "kmeans"), ("MiniBatchKMeans (4 nearest)", "minibatch_kmeans")):
        a = agg[key]
        print(f"{label:<30} {fmt(a['win_acc']):>21} {fmt(a['nbr4_doc_acc']):>21} {fmt(a['nbr4_cell_acc']):>21} "
              f"{a['nbr4_mean_cands']['mean']:8.1f} {a['train_s']['mean']:8.3f}")
        for mm in KM_MS:
            if mm == 4:
                continue
            bm = a["by_m"][mm]
            print(f"{f'  m={mm} nearest':<30} {'-':>21} {fmt(bm['doc_acc']):>21} {fmt(bm['cell_acc']):>21} "
                  f"{bm['mean_cands']['mean']:8.1f} {'-':>8}")
        print(f"{'  largest cluster (docs)':<30} {a['largest_cell_docs']['med']:>21.0f}")
        print(f"{'  iterations per run':<30} {', '.join(map(str, a['n_iter'])):>21}")
        for b in ("bsom_planar", "bsom_toroidal"):
            for side in ("lo", "hi"):
                p = a["paired"][b][side]
                if p["runs"]:
                    print(f"  {b} vs {key} m={','.join(map(str, p['m']))} ({side}, {p['km_mean_cands']['mean']:.0f} cands): "
                          f"BSom wins doc-vote {p['bsom_doc_wins']}/{p['runs']}, cell-vote {p['bsom_cell_wins']}/{p['runs']}")


def main():
    parser = argparse.ArgumentParser(description="Issue #28 news20 neighborhood class-survival benchmark")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to news20.scale")
    parser.add_argument("--quick", action="store_true", help="Run only the baseline 8x8 split=42 protocol")
    parser.add_argument("--shuffles", type=int, default=100, help="Shuffled-grid placements per run")
    parser.add_argument("--json", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()
    if args.shuffles < 1:
        parser.error("--shuffles must be at least 1")
    check_engine()

    t_start = time.perf_counter()
    X, y, classes = load_news20(args.data)
    n_classes = len(classes)

    env_info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "threads": thread_settings(),
        "sparse_som": sparse_som.__version__,
        "engine_provenance": engine_provenance(),
        "script_revision": git_revision(Path(__file__).resolve().parent),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "dataset": str(args.data.relative_to(REPO_ROOT)) if args.data.is_relative_to(REPO_ROOT) else str(args.data),
        "n_docs": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "nnz": int(X.nnz),
        "n_classes": n_classes,
        "preprocessing": "LIBSVM 1-based -> canonical float32 CSR (input rows already L2-normalized to 1.0)",
        "bsom_schedule": "linear radius from min(H, W) / 2 to 0.5",
    }
    params = {
        "quick": args.quick,
        "shuffles": args.shuffles,
        "epochs": 8,
        "test_size": 0.20,
        "init_seeds": [11, 22, 33],
        "splits": [42] if args.quick else [42, 43, 44],
        "grids": ["8x8"] if args.quick else ["8x8", "6x6", "12x12"],
        "kmeans_m": list(KM_MS),
        "minibatch_batch_size": 1024,
    }
    print("Environment:", json.dumps(env_info, indent=2))

    print("Parameters:", json.dumps(params))
    results = {"env": env_info, "params": params}

    # 1. Baseline protocol (Issue #28): 8x8, split=42, seeds 11, 22, 33, 8 epochs
    base_runs = run_single_split(X, y, n_classes, 8, 8, 8, 42, (11, 22, 33), n_shuffles=args.shuffles)
    base_agg = aggregate_runs(base_runs)
    results["baseline_8x8_split42"] = {"per_seed": base_runs, "aggregate": base_agg}

    print("\n--- Per-seed baseline (8x8, split=42, 8 epochs) ---")
    for r in base_runs:
        s = r["init_seed"]
        bp, bt, km, mb = r["bsom_planar"], r["bsom_toroidal"], r["kmeans"], r["minibatch_kmeans"]
        print(
            f"seed={s:2d} | "
            f"BSom-P win={bp['win_acc']:5.2f}% nbr={bp['nbr_doc_acc']:5.2f}% (cell={bp['nbr_cell_acc']:5.2f}%, shuf={bp['shuf_doc_acc']:4.2f}%, c={bp['nbr_mean_cands']:6.1f}) | "
            f"BSom-T win={bt['win_acc']:5.2f}% nbr={bt['nbr_doc_acc']:5.2f}% (c={bt['nbr_mean_cands']:6.1f}) | "
            f"KM win={km['win_acc']:5.2f}% nbr4={km['nbr4_doc_acc']:5.2f}% (c={km['nbr4_mean_cands']:6.1f}) | "
            f"MBKM win={mb['win_acc']:5.2f}% nbr4={mb['nbr4_doc_acc']:5.2f}% (c={mb['nbr4_mean_cands']:6.1f})"
        )
    print_table("Baseline 8x8 (split=42, seeds 11/22/33, 8 epochs)", base_agg)

    if not args.quick:
        # 2. Multi-split extension: splits 42, 43, 44 x seeds 11, 22, 33
        multi_runs = list(base_runs)
        for sp_seed in (43, 44):
            multi_runs.extend(
                run_single_split(X, y, n_classes, 8, 8, 8, sp_seed, (11, 22, 33), n_shuffles=args.shuffles)
            )
        multi_agg = aggregate_runs(multi_runs)
        results["multi_split_8x8"] = {"per_run": multi_runs, "aggregate": multi_agg}
        print_table("Multi-split 8x8 (splits 42/43/44 x seeds 11/22/33 = 9 runs)", multi_agg)

        # 3. Map size extension: 6x6 (36), 12x12 (144) on split=42 (8x8 is the baseline)
        for H, W in ((6, 6), (12, 12)):
            runs = run_single_split(X, y, n_classes, H, W, 8, 42, (11, 22, 33), n_shuffles=args.shuffles)
            agg = aggregate_runs(runs)
            results[f"size_{H}x{W}_split42"] = {"per_seed": runs, "aggregate": agg}
            print_table(f"Map size {H}x{W} ({H*W} units, split=42, seeds 11/22/33, 8 epochs)", agg)

    # Peak RSS of the whole Python process: dataset, scikit-learn models and all runs.
    peak = peak_rss_mib()
    total_s = time.perf_counter() - t_start
    results["runtime"] = {"total_wall_s": round(total_s, 2),
                          "peak_rss_mib": None if peak is None else round(peak, 1),
                          "peak_rss_scope": "whole Python process (ru_maxrss of RUSAGE_SELF)"}
    rss = "unavailable on this platform" if peak is None else f"{peak:.1f} MiB"
    print(f"\nTotal elapsed: {total_s:.2f}s | Peak RSS of the whole process: {rss}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1)
            f.write("\n")
        print(f"Wrote {args.json}")


if __name__ == "__main__":
    main()
