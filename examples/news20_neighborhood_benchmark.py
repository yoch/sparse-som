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
       - MiniBatchKMeans (max_iter=epochs)
  3. Training labels calibrate each cell (majority class and per-class counts).
  4. Held-out evaluation:
       - Winning cell alone (accuracy)
       - Neighbor-only (winner masked):
           * BSom: edge-sharing grid neighbors (<= 4 planar, exactly 4 toroidal)
           * Shuffled control: 100 random grid placements of the same BSom cells
           * KMeans / MiniBatchKMeans: 4 nearest non-winning centroids, plus
             candidate-count-matched m nearest non-winning centroids
     Both document-weighted (summed training label counts across neighbor cells)
     and cell-unweighted (each occupied neighbor cell votes once) accuracies are
     reported, along with mean/median neighbor candidate document counts.
  5. Extensions: multiple stratified splits (seeds 42, 43, 44) and map sizes
     (6x6, 8x8, 12x12).

Usage:
    python3 examples/news20_neighborhood_benchmark.py
    python3 examples/news20_neighborhood_benchmark.py --quick
    python3 examples/news20_neighborhood_benchmark.py --json results.json
"""

import argparse
import json
import os
import platform
import resource
import sys
import time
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

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = REPO_ROOT / "datasets" / "news20.scale"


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
    """Per-unit class histograms (n_units, n_classes), doc counts, and majority label."""
    counts = np.zeros((n_units, n_classes), dtype=np.int32)
    np.add.at(counts, (train_units, y_train), 1)
    cell_docs = counts.sum(axis=1)
    maj = np.where(cell_docs > 0, np.argmax(counts, axis=1), -1)
    return counts, cell_docs, maj


def eval_winner(test_units: np.ndarray, y_test: np.ndarray, maj: np.ndarray) -> float:
    pred = maj[test_units]
    return float(np.mean(pred == y_test))


def eval_neighbors(neighbor_lists, y_test: np.ndarray,
                   counts: np.ndarray, cell_docs: np.ndarray, maj: np.ndarray,
                   n_classes: int):
    """Evaluate winner-masked neighbor voting (both doc-weighted and cell-unweighted)."""
    n_test = len(y_test)
    doc_correct = 0
    cell_correct = 0
    cand_docs = np.empty(n_test, dtype=np.int32)

    for i in range(n_test):
        nbrs = neighbor_lists[i]
        cand_docs[i] = int(cell_docs[nbrs].sum()) if len(nbrs) else 0
        if cand_docs[i] == 0:
            continue

        # 1. Document-weighted vote (sum of training label counts across neighbor cells)
        doc_votes = counts[nbrs].sum(axis=0)
        if int(np.argmax(doc_votes)) == int(y_test[i]):
            doc_correct += 1

        # 2. Cell-unweighted vote (each occupied neighbor cell casts 1 vote for its majority class)
        cell_votes = np.zeros(n_classes, dtype=np.int32)
        for u in nbrs:
            lbl = maj[u]
            if lbl >= 0:
                cell_votes[lbl] += 1
        if int(np.argmax(cell_votes)) == int(y_test[i]):
            cell_correct += 1

    return {
        "doc_vote_acc": 100.0 * doc_correct / n_test,
        "cell_vote_acc": 100.0 * cell_correct / n_test,
        "mean_cands": float(np.mean(cand_docs)),
        "median_cands": float(np.median(cand_docs)),
    }


def eval_shuffled_grid(test_units: np.ndarray, y_test: np.ndarray,
                       counts: np.ndarray, cell_docs: np.ndarray, maj: np.ndarray,
                       nbr_map, n_units: int, n_classes: int,
                       n_shuffles: int = 100, seed: int = 0):
    """Average winner-masked neighbor accuracy over n_shuffles random grid placements."""
    rng = np.random.default_rng(seed)
    n_test = len(y_test)

    # Precompute neighbor index lists for each grid position
    doc_accs = np.empty(n_shuffles, dtype=np.float64)
    cell_accs = np.empty(n_shuffles, dtype=np.float64)
    cands = np.empty(n_shuffles, dtype=np.float64)

    # Vectorized per-unit lookup: for each shuffle, compute the neighbor vote table
    # for all n_units once, then index by test_units (fast: O(n_units) instead of O(n_test)).
    for r in range(n_shuffles):
        perm = rng.permutation(n_units)        # grid_pos -> cell_id
        inv_perm = np.empty(n_units, dtype=np.int32)
        inv_perm[perm] = np.arange(n_units, dtype=np.int32)

        unit_doc_pred = np.full(n_units, -1, dtype=np.int32)
        unit_cell_pred = np.full(n_units, -1, dtype=np.int32)
        unit_cands = np.zeros(n_units, dtype=np.int32)

        for u in range(n_units):
            pos = inv_perm[u]
            nbr_cells = perm[nbr_map[pos]]
            cd = int(cell_docs[nbr_cells].sum())
            unit_cands[u] = cd
            if cd > 0:
                unit_doc_pred[u] = int(np.argmax(counts[nbr_cells].sum(axis=0)))
                lbls = maj[nbr_cells]
                valid = lbls[lbls >= 0]
                if len(valid) > 0:
                    unit_cell_pred[u] = int(np.argmax(np.bincount(valid, minlength=n_classes)))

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
            som.train(X_tr, epochs=epochs)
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
                "win_acc": round(win_acc, 2),
                "nbr_doc_acc": round(nbr_res["doc_vote_acc"], 2),
                "nbr_cell_acc": round(nbr_res["cell_vote_acc"], 2),
                "nbr_mean_cands": round(nbr_res["mean_cands"], 1),
                "shuf_doc_acc": round(shuf_res["doc_vote_acc"], 2),
                "shuf_cell_acc": round(shuf_res["cell_vote_acc"], 2),
                "shuf_mean_cands": round(shuf_res["mean_cands"], 1),
            }

        target_cands = row["bsom_planar"]["nbr_mean_cands"]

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

            # Evaluate m = 1..6 nearest non-winning centroids to the winning centroid (static browsing graph)
            by_m = {}
            for m in (1, 2, 3, 4, 5, 6):
                nbr_lists = [c_order[int(u), :m].tolist() for u in te_u]
                res = eval_neighbors(nbr_lists, y_te, counts, cell_docs, maj, n_classes)
                by_m[m] = {
                    "doc_acc": round(res["doc_vote_acc"], 2),
                    "cell_acc": round(res["cell_vote_acc"], 2),
                    "mean_cands": round(res["mean_cands"], 1),
                }

            # Pick m whose mean_cands is closest to BSom planar 4-neighbor candidate count
            best_m = min(by_m.keys(), key=lambda m: abs(by_m[m]["mean_cands"] - target_cands))
            row[label] = {
                "train_s": round(dt, 3),
                "occupied": int(np.sum(cell_docs > 0)),
                "win_acc": round(win_acc, 2),
                "nbr4_doc_acc": by_m[4]["doc_acc"],
                "nbr4_cell_acc": by_m[4]["cell_acc"],
                "nbr4_mean_cands": by_m[4]["mean_cands"],
                "matched_m": best_m,
                "matched_doc_acc": by_m[best_m]["doc_acc"],
                "matched_cell_acc": by_m[best_m]["cell_acc"],
                "matched_mean_cands": by_m[best_m]["mean_cands"],
                "by_m": by_m,
            }

        per_seed.append(row)

    return per_seed


def aggregate_runs(runs):
    """Aggregate median and mean across runs for each method."""
    agg = {}
    for m in ("bsom_planar", "bsom_toroidal"):
        agg[m] = {
            "n_runs": len(runs),
            "win_acc_med": round(float(np.median([r[m]["win_acc"] for r in runs])), 2),
            "win_acc_mean": round(float(np.mean([r[m]["win_acc"] for r in runs])), 2),
            "nbr_doc_med": round(float(np.median([r[m]["nbr_doc_acc"] for r in runs])), 2),
            "nbr_doc_mean": round(float(np.mean([r[m]["nbr_doc_acc"] for r in runs])), 2),
            "nbr_cell_med": round(float(np.median([r[m]["nbr_cell_acc"] for r in runs])), 2),
            "nbr_cands_mean": round(float(np.mean([r[m]["nbr_mean_cands"] for r in runs])), 1),
            "shuf_doc_med": round(float(np.median([r[m]["shuf_doc_acc"] for r in runs])), 2),
            "shuf_cell_med": round(float(np.median([r[m]["shuf_cell_acc"] for r in runs])), 2),
            "train_s_mean": round(float(np.mean([r[m]["train_s"] for r in runs])), 3),
        }
    for m in ("kmeans", "minibatch_kmeans"):
        agg[m] = {
            "n_runs": len(runs),
            "win_acc_med": round(float(np.median([r[m]["win_acc"] for r in runs])), 2),
            "win_acc_mean": round(float(np.mean([r[m]["win_acc"] for r in runs])), 2),
            "nbr4_doc_med": round(float(np.median([r[m]["nbr4_doc_acc"] for r in runs])), 2),
            "nbr4_doc_mean": round(float(np.mean([r[m]["nbr4_doc_acc"] for r in runs])), 2),
            "nbr4_cell_med": round(float(np.median([r[m]["nbr4_cell_acc"] for r in runs])), 2),
            "nbr4_cands_mean": round(float(np.mean([r[m]["nbr4_mean_cands"] for r in runs])), 1),
            "matched_m_med": int(np.median([r[m]["matched_m"] for r in runs])),
            "matched_doc_med": round(float(np.median([r[m]["matched_doc_acc"] for r in runs])), 2),
            "matched_cands_mean": round(float(np.mean([r[m]["matched_mean_cands"] for r in runs])), 1),
            "train_s_mean": round(float(np.mean([r[m]["train_s"] for r in runs])), 3),
        }
    return agg


def print_table(title: str, agg: dict):
    print(f"\n=== {title} ===")
    print(f"{'Method':<28} {'Win med%':>8} {'Nbr doc%':>9} {'Nbr cell%':>10} {'Cands':>7} {'Time(s)':>8}")
    print("-" * 76)
    for label, key in (("BSom planar (<=4 nbrs)", "bsom_planar"), ("BSom toroidal (4 nbrs)", "bsom_toroidal")):
        a = agg[key]
        print(f"{label:<28} {a['win_acc_med']:8.2f} {a['nbr_doc_med']:9.2f} {a['nbr_cell_med']:10.2f} {a['nbr_cands_mean']:7.1f} {a['train_s_mean']:8.3f}")
    a_p = agg["bsom_planar"]
    print(f"{'Shuffled BSom (100x avg)':<28} {'—':>8} {a_p['shuf_doc_med']:9.2f} {a_p['shuf_cell_med']:10.2f} {a_p['nbr_cands_mean']:7.1f} {'—':>8}")
    for label, key in (("KMeans (4 nearest)", "kmeans"), ("MiniBatchKMeans (4 nearest)", "minibatch_kmeans")):
        a = agg[key]
        print(f"{label:<28} {a['win_acc_med']:8.2f} {a['nbr4_doc_med']:9.2f} {a['nbr4_cell_med']:10.2f} {a['nbr4_cands_mean']:7.1f} {a['train_s_mean']:8.3f}")
        mlbl = f"  └─ cand-matched (m={a['matched_m_med']})"
        print(f"{mlbl:<28} {'—':>8} {a['matched_doc_med']:9.2f} {'—':>10} {a['matched_cands_mean']:7.1f} {'—':>8}")


def main():
    parser = argparse.ArgumentParser(description="Issue #28 news20 neighborhood class-survival benchmark")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to news20.scale")
    parser.add_argument("--quick", action="store_true", help="Run only the baseline 8x8 split=42 protocol")
    parser.add_argument("--shuffles", type=int, default=100, help="Shuffled-grid placements per run")
    parser.add_argument("--json", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    t_start = time.perf_counter()
    X, y, classes = load_news20(args.data)
    n_classes = len(classes)

    env_info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", str(os.cpu_count())),
        "sparse_som": sparse_som.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "dataset": str(args.data.relative_to(REPO_ROOT)) if args.data.is_relative_to(REPO_ROOT) else str(args.data),
        "n_docs": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "nnz": int(X.nnz),
        "n_classes": n_classes,
        "preprocessing": "LIBSVM 1-based -> canonical float32 CSR (input rows already L2-normalized to 1.0)",
    }
    print("Environment:", json.dumps(env_info, indent=2))

    results = {"env": env_info}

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

        # 3. Map size extension: 6x6 (36), 8x8 (64), 12x12 (144) on split=42
        size_results = {"8x8": base_agg}
        for H, W in ((6, 6), (12, 12)):
            runs = run_single_split(X, y, n_classes, H, W, 8, 42, (11, 22, 33), n_shuffles=args.shuffles)
            agg = aggregate_runs(runs)
            size_results[f"{H}x{W}"] = agg
            results[f"size_{H}x{W}_split42"] = {"per_seed": runs, "aggregate": agg}
            print_table(f"Map size {H}x{W} ({H*W} units, split=42, seeds 11/22/33, 8 epochs)", agg)

    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    total_s = time.perf_counter() - t_start
    results["runtime"] = {"total_wall_s": round(total_s, 2), "peak_rss_mb": round(peak_rss_mb, 1)}
    print(f"\nTotal elapsed: {total_s:.2f}s | Peak RSS: {peak_rss_mb:.1f} MiB")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"Wrote {args.json}")


if __name__ == "__main__":
    main()
