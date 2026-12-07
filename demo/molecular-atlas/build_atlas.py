#!/usr/bin/env python3
"""
Build the molecular fingerprint atlas of sparse-som (#12): the same ChEMBL
molecules seen through a toroidal SOM, a PCA-2D projection and a UMAP-2D
projection, with a budget-matched retrieval comparison.

One-command regeneration (see requirements.txt; needs the sparse_som package
and a C++11 compiler for the native sparse-bsom CLI):
    python3 demo/molecular-atlas/build_atlas.py            # uses committed TSV if present
    python3 demo/molecular-atlas/build_atlas.py --fetch    # re-fetches from ChEMBL REST API
    python3 demo/molecular-atlas/build_atlas.py --out DIR  # writes DIR/index.html and DIR/mol/

Pipeline:
  1. Fetch or load ChEMBL_37 small molecules with max_phase >= 3 and canonical SMILES.
  2. Standardize with RDKit (largest fragment, uncharge, canonical SMILES), filter
     6 <= heavy_atoms <= 80 and MW <= 1000, deduplicate by standardized SMILES
     (keeping the first ChEMBL ID in string order), and record SHA-256 checksum.
  3. Deterministic 80/20 split (seed=42) after deduplication into reference and
     held-out query sets.
  4. Compute 2048-bit Morgan fingerprints (radius=2) in CSR format.
  5. Train toroidal rectangular 12x15 BSoms on CPU (-n 8 -W, Euclidean training
     metric, data-sampled initial codebook, 40 epochs, linear cooling r0=6.0 -> rN=0.5,
     std=0.3), one per seed of SOM_SEEDS; the first is the reference map.
     BMUs, quantization and topographic errors come from sparse_som.FrozenProjector.
  6. Fit PCA-2D and UMAP-2D (Jaccard distance, UMAP_NEIGHBORS x UMAP_SEEDS) on the
     references only and map the queries with them (projections.py), each in its
     own process so that its time and memory are measured alone.
  7. Evaluate exact binary Tanimoto recall@1/5/10 of the held-out queries
     (comparison.py): SOM neighborhoods of radius 0..3 on the torus, and the same
     number of candidates per query taken nearest in PCA-2D and UMAP-2D; plus the
     controls of the reference map: shuffled grid (50 permutations), K-means
     (K=180) and the PCA-2D quantile grid. With ties at the k-th similarity, the
     tied molecules share the places left by the strictly more similar ones.
  8. Write metrics.json (reference map) and comparison.json (all results and
     provenance), the static page index.html and one RDKit SVG drawing per
     molecule in mol/ (atlas_page.py). The page and drawings are not committed:
     the GitHub Pages workflow builds them.
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from rdkit import Chem, RDLogger, __version__ as RDKIT_VERSION
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

from sparse_som import FrozenProjector, topology

# the helper module next to this script, also under python -P or -I
sys.path.insert(0, str(Path(__file__).resolve().parent))
from retrieval_metrics import kth_thresholds, recall_at_k  # noqa: E402
import atlas_page  # noqa: E402
import comparison as cmp  # noqa: E402
import projections  # noqa: E402

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
TSV_PATH = HERE / "chembl37_phase3_small_molecules.tsv"
METRICS_PATH = HERE / "metrics.json"
COMPARISON_PATH = HERE / "comparison.json"
PROJECTIONS = HERE / "projections.py"

USER_AGENT = "sparse-som-molecular-atlas/1.0 (+https://github.com/yoch/sparse-som)"
CHEMBL_BASE = "https://www.ebi.ac.uk/chembl/api/data"
CHEMBL_QUERY = (
    "/molecule.json?molecule_type=Small%20molecule"
    "&max_phase__gte=3"
    "&molecule_structures__canonical_smiles__isnull=false"
    "&order_by=molecule_chembl_id&limit=1000"
)

# Hyperparameters
FP_RADIUS = 2
FP_BITS = 2048
SPLIT_SEED = 42
TRAIN_FRAC = 0.80
GRID_H = 12
GRID_W = 15
N_UNITS = GRID_H * GRID_W
EPOCHS = 40
TOROIDAL = True
R0 = 6.0
RN = 0.5
STD_COEFF = 0.3
EXEMPLARS_PER_CELL = 3
SHUFFLE_REPS = 50
KS = (1, 5, 10)

# Comparison protocol, fixed before looking at its results
SOM_SEEDS = (42, 43, 44)          # native -S; 42 is the reference map (controls, page)
UMAP_NEIGHBORS = (15, 50)         # with min_dist=0.1, Jaccard distance (projections.UMAP_FIXED)
UMAP_SEEDS = (42, 43, 44)         # the page shows seed 42 of each n_neighbors
RADII = (0, 1, 2, 3)              # SOM Chebyshev radii on the torus
CURVE_BUDGETS = (1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300, 500, 700, 1000, 1500, 2458)
COORD_DECIMALS = 4                # coordinates are rounded once, before any evaluation
DEFAULT_RADIUS = 1
DEFAULT_MOLECULE = None           # first held-out query when None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_chembl_tsv(out_path: Path) -> dict:
    """Download versioned ChEMBL small molecules (max_phase >= 3) into a stable TSV."""
    req_status = urllib.request.Request(
        f"{CHEMBL_BASE}/status.json",
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
    )
    with urllib.request.urlopen(req_status, timeout=20) as r:
        status = json.loads(r.read().decode("utf-8"))
    db_version = status.get("chembl_db_version", "unknown")
    release_date = status.get("chembl_release_date", "unknown")

    rows = []
    next_url = CHEMBL_QUERY
    page = 0
    while next_url:
        page += 1
        full_url = next_url if next_url.startswith("http") else f"https://www.ebi.ac.uk{next_url}"
        if not next_url.startswith("/chembl") and not next_url.startswith("http"):
            full_url = f"{CHEMBL_BASE}{next_url}"
        req = urllib.request.Request(
            full_url,
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            payload = json.loads(r.read().decode("utf-8"))
        for m in payload.get("molecules", []):
            cid = m.get("molecule_chembl_id") or ""
            structs = m.get("molecule_structures") or {}
            smi = structs.get("canonical_smiles") or ""
            if not cid or not smi:
                continue
            name = (m.get("pref_name") or "").replace("\t", " ").replace("\n", " ").strip()
            phase = m.get("max_phase")
            phase_str = str(phase) if phase is not None else ""
            rows.append((cid, name, phase_str, smi))
        next_url = payload.get("page_meta", {}).get("next")
        print(f"  fetched page {page}: {len(rows)} compounds so far...", flush=True)

    rows.sort(key=lambda r: r[0])
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["chembl_id", "pref_name", "max_phase", "raw_smiles"])
        w.writerows(rows)

    return {
        "chembl_db_version": db_version,
        "chembl_release_date": release_date,
        "raw_rows": len(rows),
    }


def load_and_standardize(tsv_path: Path):
    """Standardize SMILES with RDKit, filter size, deduplicate by canonical SMILES."""
    lfc = rdMolStandardize.LargestFragmentChooser()
    uncharger = rdMolStandardize.Uncharger()
    fgen = rdFingerprintGenerator.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_BITS)

    raw_count = 0
    parse_fail = 0
    size_filtered = 0
    dup_removed = 0
    seen_smiles = {}
    records = []

    with open(tsv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            raw_count += 1
            cid = row["chembl_id"].strip()
            name = row["pref_name"].strip()
            phase = float(row["max_phase"]) if row["max_phase"] else 0.0
            raw_smi = row["raw_smiles"].strip()

            mol = Chem.MolFromSmiles(raw_smi)
            if mol is None:
                parse_fail += 1
                continue
            try:
                mol = lfc.choose(mol)
                mol = uncharger.uncharge(mol)
                Chem.SanitizeMol(mol)
            except Exception:
                parse_fail += 1
                continue

            n_heavy = mol.GetNumHeavyAtoms()
            mw = Descriptors.MolWt(mol)
            if n_heavy < 6 or n_heavy > 80 or mw > 1000.0:
                size_filtered += 1
                continue

            std_smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
            if std_smi in seen_smiles:
                dup_removed += 1
                continue
            seen_smiles[std_smi] = cid

            fp = fgen.GetFingerprint(mol)
            on_bits = list(fp.GetOnBits())
            if not on_bits:
                size_filtered += 1
                continue

            logp = Descriptors.MolLogP(mol)
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
            records.append({
                "chembl_id": cid,
                "name": name or cid,
                "max_phase": phase,
                "smiles": std_smi,
                "mw": round(float(mw), 1),
                "logp": round(float(logp), 2),
                "n_bits": len(on_bits),
                "on_bits": on_bits,
                "scaffold": scaf,
            })

    stats = {
        "raw_count": raw_count,
        "parse_fail": parse_fail,
        "size_filtered": size_filtered,
        "duplicates_removed": dup_removed,
        "kept_unique": len(records),
    }
    return records, stats


def records_to_csr(records, indices):
    indptr = [0]
    cols = []
    for idx in indices:
        bits = records[idx]["on_bits"]
        cols.extend(bits)
        indptr.append(len(cols))
    data = np.ones(len(cols), dtype=np.float32)
    return sp.csr_matrix(
        (data, np.asarray(cols, dtype=np.int32), np.asarray(indptr, dtype=np.int32)),
        shape=(len(indices), FP_BITS),
        dtype=np.float32,
    )


def write_libsvm(csr: sp.csr_matrix, path: Path):
    with open(path, "w", encoding="utf-8") as f:
        for i in range(csr.shape[0]):
            s, e = csr.indptr[i], csr.indptr[i + 1]
            cols = csr.indices[s:e]
            pairs = " ".join(f"{int(c)}:1" for c in cols)
            f.write(f"0 {pairs}\n")


def read_binary_codebook(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        header = f.readline().decode("ascii").strip()
        H, W, D = map(int, header.split())
        raw = f.read()
    arr = np.frombuffer(raw, dtype=np.float32).reshape(H, W, D).copy()
    return arr


def ensure_bsom_binary() -> Path:
    """The native CLI of this checkout (make rebuilds it when its sources changed)."""
    bsom_bin = REPO_ROOT / "build" / "sparse-bsom"
    subprocess.run(["make", "-s", "-C", str(REPO_ROOT / "src"), "mk-bsom"], check=True,
                   stdout=subprocess.DEVNULL)
    return bsom_bin


def train_bsom_cpu(X_ref: sp.csr_matrix, threads: int, seed: int = SPLIT_SEED):
    """Train toroidal rectangular BSom on CPU via native sparse-bsom CLI (-n 8 -W -I -S)."""
    bsom_bin = ensure_bsom_binary()
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        in_svm = td_path / "train.libsvm"
        out_bin = td_path / "out_cb.bin"
        write_libsvm(X_ref, in_svm)

        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(threads)

        cmd = [
            str(bsom_bin),
            "-i", str(in_svm),
            "-y", str(GRID_H),
            "-x", str(GRID_W),
            "-d", str(FP_BITS),
            "-o", str(out_bin),
            "-n", "8",          # RECT topology
            "-W",               # toroidal wrap-around
            "-I",               # native data-based prototype initialization (#27/#34)
            "-S", str(seed),
            "-T", str(EPOCHS),
            "-r", str(R0),
            "-R", str(RN),
            "-s", str(STD_COEFF),
            "-v",
        ]

        # outputs go to files: the polling loop below does not read pipes
        out_log = td_path / "stdout.txt"
        err_log = td_path / "stderr.txt"
        t0 = time.perf_counter()
        with open(out_log, "w") as fo, open(err_log, "w") as fe:
            proc = subprocess.Popen(cmd, env=env, stdout=fo, stderr=fe)
        # Peak RSS of sparse-bsom itself (VmHWM of its own address space, Linux
        # only), sampled until it exits. getrusage(RUSAGE_CHILDREN) would also
        # count the forked copy of this Python process.
        hwm_kib = None
        status = Path(f"/proc/{proc.pid}/status")
        while proc.poll() is None:
            try:
                for line in status.read_text().splitlines():
                    if line.startswith("VmHWM:"):
                        hwm_kib = max(hwm_kib or 0, int(line.split()[1]))
            except (OSError, ValueError):
                pass
            time.sleep(0.001)
        wall_total = time.perf_counter() - t0
        stdout, stderr = out_log.read_text(), err_log.read_text()
        if proc.returncode != 0:
            raise subprocess.CalledProcessError(proc.returncode, cmd, stdout, stderr)
        peak_rss_mb = hwm_kib / 1024.0 if hwm_kib else None

        # Parse pure training elapsed time reported by sparse-bsom
        train_elapsed = wall_total
        m = re.search(r"Finished: elapsed\s+([0-9.eE+-]+)s", stdout)
        if m:
            train_elapsed = float(m.group(1))

        cb = read_binary_codebook(out_bin)
        return cb, train_elapsed, wall_total, peak_rss_mb


def project(proj: FrozenProjector, X: sp.csr_matrix, cb: np.ndarray):
    """BMUs (flat unit indices) with sparse_som, its quantization and topographic
    errors (toroidal grid distance), and each row's exact Euclidean distance to its BMU."""
    H, W, D = cb.shape
    yx = proj.bmus(X, tg_error=True, qt_error=True)
    units = (yx[:, 0] * W + yx[:, 1]).astype(np.int64)
    protos = cb.reshape(H * W, D).astype(np.float64)
    dists = np.empty(X.shape[0])
    for i in range(X.shape[0]):
        diff = protos[units[i]].copy()
        s_, e_ = X.indptr[i], X.indptr[i + 1]
        diff[X.indices[s_:e_]] -= X.data[s_:e_]
        dists[i] = np.sqrt(np.dot(diff, diff))
    return units, dists, float(proj.quantization_error), float(proj.topographic_error)


def compute_umatrix_rect(cb: np.ndarray, toroidal: bool = True) -> np.ndarray:
    """8-neighbor RECT U-matrix (mean Euclidean distance to adjacent prototypes)."""
    H, W, D = cb.shape
    umat = np.zeros((H, W), dtype=np.float64)
    for y in range(H):
        for x in range(W):
            dists = []
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    if toroidal:
                        ny, nx = (y + dy) % H, (x + dx) % W
                    else:
                        ny, nx = y + dy, x + dx
                        if not (0 <= ny < H and 0 <= nx < W):
                            continue
                    diff = cb[y, x].astype(np.float64) - cb[ny, nx].astype(np.float64)
                    dists.append(float(np.sqrt(np.dot(diff, diff))))
            umat[y, x] = float(np.mean(dists)) if dists else 0.0
    return umat


def compute_topology_diagnostics(X_ref: sp.csr_matrix, ref_bmus: np.ndarray,
                                 records: list, ref_idx: np.ndarray,
                                 H: int, W: int, toroidal: bool = True) -> dict:
    """Border/interior occupancy, intra/neighbor/global Tanimoto, and Murcko scaffold co-location."""
    counts = np.bincount(ref_bmus, minlength=H * W).reshape(H, W)
    border_mask = np.zeros((H, W), dtype=bool)
    border_mask[0, :] = True
    border_mask[-1, :] = True
    border_mask[:, 0] = True
    border_mask[:, -1] = True
    border_mean = float(np.mean(counts[border_mask]))
    interior_mean = float(np.mean(counts[~border_mask]))

    # Exact pairwise Tanimoto on reference set
    bits = np.asarray(X_ref.sum(axis=1)).ravel().astype(np.float64)
    inter = X_ref.dot(X_ref.T).toarray().astype(np.float64)
    union = bits[:, None] + bits[None, :] - inter
    T = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    N = X_ref.shape[0]
    tri_i, tri_j = np.triu_indices(N, k=1)
    global_tani = float(np.mean(T[tri_i, tri_j]))

    # Intra-cell and adjacent-cell mean Tanimoto
    intra_vals = []
    nbr_vals = []
    members = [np.where(ref_bmus == u)[0] for u in range(H * W)]
    for u in range(H * W):
        m = members[u]
        if len(m) >= 2:
            sub = T[np.ix_(m, m)]
            ii, jj = np.triu_indices(len(m), k=1)
            intra_vals.append(sub[ii, jj])
        y, x = divmod(u, W)
        for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
            ny = (y + dy) % H if toroidal else y + dy
            nx = (x + dx) % W if toroidal else x + dx
            if 0 <= ny < H and 0 <= nx < W:
                v = ny * W + nx
                mv = members[v]
                if len(m) > 0 and len(mv) > 0:
                    nbr_vals.append(T[np.ix_(m, mv)].ravel())
    intra_tani = float(np.mean(np.concatenate(intra_vals))) if intra_vals else 0.0
    nbr_tani = float(np.mean(np.concatenate(nbr_vals))) if nbr_vals else 0.0

    # Bemis-Murcko scaffold co-location (pairs sharing a non-empty scaffold)
    by_scaf = {}
    for pos, ridx in enumerate(ref_idx):
        sc = records[int(ridx)]["scaffold"]
        if sc:
            by_scaf.setdefault(sc, []).append(int(ref_bmus[pos]))
    same_cell = 0
    ring1 = 0
    total_pairs = 0
    for cells in by_scaf.values():
        k = len(cells)
        if k < 2:
            continue
        for a in range(k):
            ya, xa = divmod(cells[a], W)
            for b in range(a + 1, k):
                yb, xb = divmod(cells[b], W)
                dy = abs(ya - yb)
                dx = abs(xa - xb)
                if toroidal:
                    dy = min(dy, H - dy)
                    dx = min(dx, W - dx)
                d = max(dy, dx)
                total_pairs += 1
                if d == 0:
                    same_cell += 1
                if d <= 1:
                    ring1 += 1
    return {
        "border_mean_occupancy": round(border_mean, 2),
        "interior_mean_occupancy": round(interior_mean, 2),
        "intra_cell_mean_tanimoto": round(intra_tani, 4),
        "neighbor_cell_mean_tanimoto": round(nbr_tani, 4),
        "global_mean_tanimoto": round(global_tani, 4),
        "murcko_same_cell_pct": round(100.0 * same_cell / total_pairs, 2) if total_pairs else 0.0,
        "murcko_ring1_pct": round(100.0 * ring1 / total_pairs, 2) if total_pairs else 0.0,
        "murcko_scaffold_pairs": total_pairs,
    }


def run_kmeans_baseline(X_ref: sp.csr_matrix, init_centroids: np.ndarray, n_iter: int = 20):
    """Euclidean Lloyd K-means baseline with K = U clusters, started from K distinct
    reference rows (drawn with the split's generator, not the BSom's initial codebook)."""
    K, D = init_centroids.shape
    C = init_centroids.astype(np.float64).copy()
    x2 = np.asarray(X_ref.power(2).sum(axis=1)).ravel().astype(np.float64)
    for _ in range(n_iter):
        c2 = np.einsum("ij,ij->i", C, C)
        d2 = c2[None, :] - 2.0 * X_ref.dot(C.T) + x2[:, None]
        labels = np.argmin(d2, axis=1)
        counts = np.bincount(labels, minlength=K)
        # Sparse one-hot assignment matrix (K, N) @ X_ref (N, D)
        A = sp.csr_matrix(
            (np.ones(X_ref.shape[0], dtype=np.float64), (labels, np.arange(X_ref.shape[0]))),
            shape=(K, X_ref.shape[0]),
        )
        sums = A.dot(X_ref).toarray()
        nonempty = counts > 0
        C[nonempty] = sums[nonempty] / counts[nonempty, None]
    return C.astype(np.float32)


def evaluate_tanimoto_retrieval(X_ref: sp.csr_matrix, X_qry: sp.csr_matrix,
                                ref_bmus: np.ndarray, qry_bmus: np.ndarray,
                                km_centroids: np.ndarray, H: int, W: int,
                                Z_ref: np.ndarray, Z_qry: np.ndarray):
    """Exact binary Tanimoto recall@k and candidate counts for held-out queries.

    recall@k is the fraction of the k nearest reference molecules (by exact
    Tanimoto similarity) found among the candidates. The molecules strictly
    more similar than the k-th one are all among the k nearest and count one
    each; the molecules tied with the k-th one share the remaining places, so
    a tied candidate never stands in for a missed, strictly more similar one
    (see retrieval_metrics.py).
    """
    U = H * W
    N_qry = X_qry.shape[0]
    N_ref = X_ref.shape[0]
    ref_bits = np.asarray(X_ref.sum(axis=1)).ravel().astype(np.float64)
    qry_bits = np.asarray(X_qry.sum(axis=1)).ravel().astype(np.float64)

    # Exact binary Tanimoto matrix (N_qry, N_ref)
    inter = X_qry.dot(X_ref.T).toarray().astype(np.float64)
    union = qry_bits[:, None] + ref_bits[None, :] - inter
    tanimoto = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    # per query, the k-th best similarity and the number of reference
    # molecules strictly more similar than it
    kth, n_above = {}, {}
    for k in KS:
        kth[k], n_above[k] = kth_thresholds(tanimoto, k)
    mean_top1_tanimoto = float(np.mean(tanimoto.max(axis=1)))

    def score(cands_of):
        """cands_of(i): the candidate reference rows of query i (no duplicates)."""
        counts = np.empty(N_qry, dtype=np.int64)
        recalls = {k: np.empty(N_qry) for k in KS}
        for i in range(N_qry):
            cands = cands_of(i)
            counts[i] = len(cands)
            sims = tanimoto[i, cands]
            for k in KS:
                recalls[k][i] = recall_at_k(sims, kth[k][i], n_above[k][i], k)
        return {
            "mean_candidates": round(float(np.mean(counts)), 1),
            "median_candidates": round(float(np.median(counts)), 1),
            "cand_frac_pct": round(100.0 * float(np.mean(counts)) / N_ref, 2),
            **{f"recall@{k}": round(100.0 * float(np.mean(recalls[k])), 2) for k in KS},
        }

    def by_cells(members, cells_of):
        empty = np.empty(0, dtype=np.int64)
        def cands_of(i):
            cells = cells_of(i)
            return np.concatenate([members[c] for c in cells]) if cells else empty
        return cands_of

    def ring(u, moore):
        """u and its 4 (or 8, Moore) neighbors on the toroidal grid."""
        y, x = divmod(int(u), W)
        steps = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
        if moore:
            steps += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
        return [((y + dy) % H) * W + (x + dx) % W for dy, dx in steps]

    # 1-3. BSom: winning cell, + 4 orthogonal neighbors, + 8 Moore neighbors
    som_members = [np.where(ref_bmus == u)[0] for u in range(U)]
    som_win = score(by_cells(som_members, lambda i: [int(qry_bmus[i])]))
    som_nbr4 = score(by_cells(som_members, lambda i: ring(qry_bmus[i], False)))
    som_nbr8 = score(by_cells(som_members, lambda i: ring(qry_bmus[i], True)))

    # 4. Shuffled grid: the same cells, placed at random (averaged over SHUFFLE_REPS)
    rng = np.random.default_rng(SPLIT_SEED)
    keys = ["mean_candidates", "median_candidates", "cand_frac_pct"] + [f"recall@{k}" for k in KS]
    shuf = {False: {k: [] for k in keys}, True: {k: [] for k in keys}}
    for _ in range(SHUFFLE_REPS):
        perm = rng.permutation(U)          # the cell placed at position p is perm[p]
        pos = np.empty(U, dtype=np.int64)
        pos[perm] = np.arange(U)
        for moore in (False, True):
            r = score(by_cells(som_members,
                               lambda i: [int(perm[p]) for p in ring(pos[qry_bmus[i]], moore)]))
            for k in keys:
                shuf[moore][k].append(r[k])
    shuf_nbr4 = {k: round(float(np.mean(v)), 2) for k, v in shuf[False].items()}
    shuf_nbr8 = {k: round(float(np.mean(v)), 2) for k, v in shuf[True].items()}

    # 5. K-means: the nearest 1, 2 and 5 centroids
    km = km_centroids.astype(np.float64)
    km_w2 = np.einsum("ij,ij->i", km, km)
    ref_x2 = np.asarray(X_ref.power(2).sum(axis=1)).ravel().astype(np.float64)
    qry_x2 = np.asarray(X_qry.power(2).sum(axis=1)).ravel().astype(np.float64)
    km_ref_labels = np.argmin(km_w2[None, :] - 2.0 * X_ref.dot(km.T) + ref_x2[:, None], axis=1)
    km_qry_order = np.argsort(km_w2[None, :] - 2.0 * X_qry.dot(km.T) + qry_x2[:, None], axis=1)
    km_members = [np.where(km_ref_labels == c)[0] for c in range(U)]
    km_res = {m: score(by_cells(km_members, lambda i, m=m: [int(c) for c in km_qry_order[i, :m]]))
              for m in (1, 2, 5)}

    # 6. PCA-2D quantile 12x15 grid (not toroidal): winning cell + 8 neighbors.
    # Z_ref, Z_qry: the PCA-2D coordinates of the comparison (references only fit).
    q0 = np.quantile(Z_ref[:, 0], np.linspace(0, 1, H + 1))[1:-1]
    q1 = np.quantile(Z_ref[:, 1], np.linspace(0, 1, W + 1))[1:-1]
    pca_ref_u = np.searchsorted(q0, Z_ref[:, 0]) * W + np.searchsorted(q1, Z_ref[:, 1])
    pca_qry_u = np.searchsorted(q0, Z_qry[:, 0]) * W + np.searchsorted(q1, Z_qry[:, 1])
    pca_members = [np.where(pca_ref_u == u)[0] for u in range(U)]

    def pca_cells(i):
        y, x = divmod(int(pca_qry_u[i]), W)
        return [ny * W + nx for ny in (y - 1, y, y + 1) for nx in (x - 1, x, x + 1)
                if 0 <= ny < H and 0 <= nx < W]
    pca_nbr8 = score(by_cells(pca_members, pca_cells))

    return {
        "n_reference": int(N_ref),
        "n_queries": int(N_qry),
        "mean_true_top1_tanimoto": round(mean_top1_tanimoto, 4),
        "recall_ties": "candidates strictly more similar than the k-th neighbor count one each; candidates tied with it fill the remaining places",
        "bsom_winning_cell": som_win,
        "bsom_win_plus_4nbr": som_nbr4,
        "bsom_win_plus_8nbr": som_nbr8,
        "shuffled_win_plus_4nbr": shuf_nbr4,
        "shuffled_win_plus_8nbr": shuf_nbr8,
        "kmeans_winning_cluster": km_res[1],
        "kmeans_top2_centroids": km_res[2],
        "kmeans_top5_centroids": km_res[5],
        "pca2d_quantile_grid_win_plus_8nbr": pca_nbr8,
    }


def render_mol_svg(smiles: str, width: int = 210, height: int = 150) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    rdMolDraw2D.PrepareMolForDrawing(mol)
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.clearBackground = False
    opts.padding = 0.08
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    # Strip XML header, verbose class attrs, and excess float precision for compact static demo
    svg = re.sub(r"<\?xml[^>]*\?>\s*", "", svg)
    svg = re.sub(r"<!--.*?-->", "", svg, flags=re.S)
    svg = re.sub(r"\sclass='[^']*'", "", svg)
    svg = re.sub(r"(\d+\.\d)\d+", r"\1", svg)
    svg = re.sub(r"\s+", " ", svg).strip()
    return svg


def tanimoto(A: sp.csr_matrix, B: sp.csr_matrix) -> np.ndarray:
    """Exact binary Tanimoto similarity of the rows of A against the rows of B."""
    a = np.asarray(A.sum(axis=1)).ravel().astype(np.float64)
    b = np.asarray(B.sum(axis=1)).ravel().astype(np.float64)
    inter = A.dot(B.T).toarray().astype(np.float64)
    union = a[:, None] + b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def bench_helpers():
    """Provenance helpers shared with python/examples/news20_neighborhood_benchmark.py."""
    path = REPO_ROOT / "python" / "examples" / "news20_neighborhood_benchmark.py"
    spec = importlib.util.spec_from_file_location("_news20_benchmark", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")


def run_worker(method: str, inp: Path, out: Path, threads: int, **kw):
    """One projections.py worker in a fresh process: its cost record and arrays."""
    env = os.environ.copy()
    env.update({v: str(threads) for v in THREAD_ENV})
    cmd = [sys.executable, str(PROJECTIONS), "worker", method, str(inp), str(out)]
    for k, v in kw.items():
        cmd += [f"--{k.replace('_', '-')}", str(v)]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd, proc.stdout, proc.stderr)
    cost = json.loads(proc.stdout.strip().splitlines()[-1])
    with np.load(out) as d:
        return cost, {k: d[k] for k in d.files}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def spread(values) -> dict:
    v = np.asarray(values, dtype=np.float64)
    return {"mean": round(float(v.mean()), 2), "min": round(float(v.min()), 2), "max": round(float(v.max()), 2)}


def fmt_spread(values, unit="s", digits=2) -> str:
    v = np.asarray(values, dtype=np.float64)
    if len(v) == 1 or v.min() == v.max():
        return f"{v.mean():.{digits}f} {unit}"
    return f"{v.mean():.{digits}f} {unit} [{v.min():.{digits}f}–{v.max():.{digits}f}]"


def main():
    parser = argparse.ArgumentParser(description="Build the sparse-som molecular atlas and its SOM/PCA/UMAP comparison")
    parser.add_argument("--fetch", action="store_true", help="Re-download ChEMBL subset from EBI REST API")
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 2,
                        help="threads of the native BSom (OpenMP) and of the projection workers (BLAS, numba)")
    parser.add_argument("--out", type=Path, default=HERE, help="directory of the generated index.html and mol/")
    args = parser.parse_args()
    html_path = args.out / "index.html"
    bench = bench_helpers()
    t_build = time.perf_counter()

    chembl_meta = {"chembl_db_version": "ChEMBL_37", "chembl_release_date": "2026-05-01"}
    if args.fetch or not TSV_PATH.exists():
        print("Fetching ChEMBL small molecules (max_phase >= 3)...", flush=True)
        chembl_meta = fetch_chembl_tsv(TSV_PATH)

    tsv_sha = sha256_file(TSV_PATH)
    print(f"TSV: {TSV_PATH.name} (SHA-256: {tsv_sha})", flush=True)

    print("Standardizing and computing 2048-bit Morgan (radius=2) fingerprints...", flush=True)
    records, std_stats = load_and_standardize(TSV_PATH)
    print(f"Standardization: {std_stats}", flush=True)

    # Deterministic 80/20 split after deduplication
    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(len(records))
    n_ref = int(round(len(records) * TRAIN_FRAC))
    ref_idx = perm[:n_ref]
    qry_idx = perm[n_ref:]

    X_ref = records_to_csr(records, ref_idx)
    X_qry = records_to_csr(records, qry_idx)

    # K-means starts from K distinct reference rows (the BSom samples its own, with -I -S)
    init_rows = rng.choice(n_ref, size=N_UNITS, replace=False)
    km_init = X_ref[init_rows].toarray().astype(np.float32)

    # ---- SOMs, one per seed; the first is the reference map ----
    soms = []
    for seed in SOM_SEEDS:
        print(f"Training {GRID_H}x{GRID_W} toroidal BSom, seed {seed} ({args.threads} threads, {EPOCHS} epochs)...", flush=True)
        cb, train_s, wall_s, peak_rss_mb = train_bsom_cpu(X_ref, args.threads, seed)
        proj = FrozenProjector(cb, topol=topology.RECT, toroidal=TOROIDAL)
        ref_bmus, ref_dsts, ref_qe, ref_te = project(proj, X_ref, cb)
        qry_bmus, qry_dsts, qry_qe, qry_te = project(proj, X_qry, cb)
        rss = f"{peak_rss_mb:.1f} MiB" if peak_rss_mb is not None else "n/a"
        print(f"  trained in {train_s:.3f}s (wall {wall_s:.3f}s, sparse-bsom peak RSS {rss})", flush=True)
        soms.append({"seed": seed, "cb": cb, "ref_units": ref_bmus, "qry_units": qry_bmus, "ref_dsts": ref_dsts,
                     "qry_dsts": qry_dsts,
                     "train_s": train_s, "wall_s": wall_s, "peak_rss_mb": peak_rss_mb,
                     "ref_qe": ref_qe, "ref_te": ref_te, "qry_qe": qry_qe, "qry_te": qry_te,
                     "occupied": int(len(np.unique(ref_bmus)))})
    som0 = soms[0]

    # ---- projections, each in its own process (references only fit) ----
    proj_runs = []
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        inp = td / "fingerprints.npz"
        projections.save_inputs(inp, X_ref, X_qry)
        for s in soms:
            som_in = td / f"som{s['seed']}.npz"
            projections.save_inputs(som_in, X_ref, X_qry, codebook=s["cb"])
            cost, arr = run_worker("som", som_in, td / "out.npz", args.threads)
            if not np.array_equal(arr["qry_units"], s["qry_units"]):
                raise RuntimeError("the SOM worker and the build disagree on the query BMUs")
            s["query_cost"] = cost
        print("Fitting PCA-2D on the references...", flush=True)
        cost, arr = run_worker("pca", inp, td / "out.npz", args.threads)
        proj_runs.append({"key": "pca", "config": "PCA-2D", "n_neighbors": None, "seed": None, "cost": cost,
                          "Z_ref": np.round(arr["Z_ref"], COORD_DECIMALS), "Z_qry": np.round(arr["Z_qry"], COORD_DECIMALS)})
        for nn in UMAP_NEIGHBORS:
            for seed in UMAP_SEEDS:
                print(f"Fitting UMAP-2D (Jaccard, n_neighbors={nn}, seed {seed}) on the references...", flush=True)
                cost, arr = run_worker("umap", inp, td / "out.npz", args.threads, n_neighbors=nn, seed=seed)
                print(f"  fit {cost['fit_s']}s, transform {cost['transform_s']}s, warm-up {cost['warmup_s']}s, "
                      f"peak RSS {cost['peak_rss_mib']} MiB", flush=True)
                proj_runs.append({"key": f"umap{nn}", "config": f"UMAP-2D n_neighbors={nn}", "n_neighbors": nn,
                                  "seed": seed, "cost": cost,
                                  "Z_ref": np.round(arr["Z_ref"], COORD_DECIMALS),
                                  "Z_qry": np.round(arr["Z_qry"], COORD_DECIMALS)})
    pca = proj_runs[0]

    # ---- reference map: diagnostics and historical controls ----
    umat = compute_umatrix_rect(som0["cb"], toroidal=TOROIDAL)
    diagnostics = compute_topology_diagnostics(X_ref, som0["ref_units"], records, ref_idx, GRID_H, GRID_W, toroidal=TOROIDAL)
    print("Running K-means baseline and the controls of the reference map...", flush=True)
    km_centroids = run_kmeans_baseline(X_ref, km_init, n_iter=EPOCHS)
    eval_res = evaluate_tanimoto_retrieval(X_ref, X_qry, som0["ref_units"], som0["qry_units"], km_centroids,
                                           GRID_H, GRID_W, pca["Z_ref"], pca["Z_qry"])

    # ---- budget-matched comparison on the held-out queries ----
    print("Budget-matched comparison...", flush=True)
    tani_q = tanimoto(X_qry, X_ref)
    ret = cmp.Retrieval(tani_q, KS)
    som_eval = {s["seed"]: cmp.evaluate_som(ret, s["ref_units"], s["qry_units"], RADII, GRID_H, GRID_W) for s in soms}
    budgets = {(seed, r): som_eval[seed][r]["counts"] for seed in SOM_SEEDS for r in RADII}
    for run in proj_runs:
        orders = cmp.projection_orders(run["Z_ref"], run["Z_qry"])
        run["eval"] = cmp.evaluate_budgets(ret, orders, budgets)
        run["curve"] = cmp.fixed_budget_curve(ret, orders, CURVE_BUDGETS)

    per_run, table = [], []
    groups = [("som", "SOM 12×15 torus", None)] + [(k, c, None) for k, c in
                                                     dict.fromkeys((r["key"], r["config"]) for r in proj_runs)]
    for r in RADII:
        pooled = np.concatenate([som_eval[s][r]["counts"] for s in SOM_SEEDS])
        for key, label, _ in groups:
            if key == "som":
                runs = {s: [cmp.recall_summary(som_eval[s][r]["hits"], som_eval[s][r]["counts"])] for s in SOM_SEEDS}
                for s in SOM_SEEDS:
                    per_run.append({"view": key, "seed": s, "som_seed": s, "radius": r, **runs[s][0]})
                desc = f"{len(SOM_SEEDS)} SOM seeds"
            else:
                runs = {}
                for run in (x for x in proj_runs if x["key"] == key):
                    runs[run["seed"]] = []
                    for s in SOM_SEEDS:
                        e = run["eval"][(s, r)]
                        summ = cmp.recall_summary(e["hits"], e["counts"])
                        runs[run["seed"]].append(summ)
                        per_run.append({"view": key, "seed": run["seed"], "som_seed": s, "radius": r, **summ})
                desc = (f"budgets of {len(SOM_SEEDS)} SOM seeds" if key == "pca"
                        else f"{len(UMAP_SEEDS)} UMAP seeds × budgets of {len(SOM_SEEDS)} SOM seeds")
            row = {"radius": r, "view": key, "label": label, "runs": desc,
                   "candidates": cmp.count_stats(pooled)}
            for k in KS:
                # one value per seed of the view (mean over the SOM budget vectors), then their spread
                vals = [np.mean([x[f"recall@{k}"] for x in lst]) for lst in runs.values()]
                if key == "pca":
                    vals = [x[f"recall@{k}"] for x in runs[None]]
                row[f"recall@{k}"] = spread(vals)
            table.append(row)

    # paired per-query comparison with the reference SOM, displayed runs (seed 42)
    paired = []
    shown = {"pca": pca, **{f"umap{nn}": next(x for x in proj_runs if x["key"] == f"umap{nn}" and x["seed"] == UMAP_SEEDS[0])
                            for nn in UMAP_NEIGHBORS}}
    for r in RADII:
        for key, run in shown.items():
            for k in KS:
                a = run["eval"][(som0["seed"], r)]["hits"][k]
                b = som_eval[som0["seed"]][r]["hits"][k]
                paired.append({"radius": r, "view": key, "k": k, "view_better": int(np.sum(a > b)),
                               "equal": int(np.sum(a == b)), "som_better": int(np.sum(a < b))})

    # ---- page data ----
    print("Rendering RDKit 2D SVGs and the page...", flush=True)
    order = np.concatenate([ref_idx, qry_idx])
    mols = {"id": [], "name": [], "phase": [], "mw": [], "logp": [], "n_bits": [], "query": [],
            # Euclidean distance of each fingerprint to the prototype of its cell (reference map)
            "proto_dist": [round(float(d), 3) for d in np.concatenate([som0["ref_dsts"], som0["qry_dsts"]])]}
    for pos, ridx in enumerate(order):
        rec = records[int(ridx)]
        mols["id"].append(rec["chembl_id"])
        mols["name"].append(rec["name"])
        mols["phase"].append(int(rec["max_phase"]) if float(rec["max_phase"]).is_integer() else rec["max_phase"])
        mols["mw"].append(rec["mw"])
        mols["logp"].append(rec["logp"])
        mols["n_bits"].append(rec["n_bits"])
        mols["query"].append(int(pos >= n_ref))
    nbrs = (atlas_page.neighbor_lists(tanimoto(X_ref, X_ref), KS, exclude_diagonal=True)
            + atlas_page.neighbor_lists(tani_q, KS))
    views = [{"key": "som", "label": f"SOM {GRID_H}×{GRID_W} torus (seed {som0['seed']})", "short": "SOM"}]
    for key, run in shown.items():
        xy = np.concatenate([run["Z_ref"], run["Z_qry"]]).ravel()
        label = "PCA-2D" if key == "pca" else f"UMAP-2D, n_neighbors={run['n_neighbors']} (seed {run['seed']})"
        short = "PCA" if key == "pca" else f"UMAP {run['n_neighbors']}"
        views.append({"key": key, "label": label, "short": short, "xy": [float(v) for v in xy]})
    check = {"som": {str(r): [som_eval[som0["seed"]][r]["hits"][k].tolist() for k in KS] for r in RADII}}
    for key, run in shown.items():
        check[key] = {str(r): [run["eval"][(som0["seed"], r)]["hits"][k].tolist() for k in KS] for r in RADII}

    mw_all = np.array(mols["mw"])
    mw_scale = [float(np.floor(np.percentile(mw_all, 2) / 50) * 50), float(np.ceil(np.percentile(mw_all, 98) / 50) * 50)]
    colors = {"som": "#257de0", "pca": "#f47230", "umap15": "#00b894", "umap50": "#f2a600"}
    curve_series = [{"label": f"SOM, radius 0–{RADII[-1]}", "color": colors["som"], "line": True, "marker": True,
                     "points": [{"x_pct": 100.0 * float(np.mean([np.mean(som_eval[s][r]["counts"]) for s in SOM_SEEDS])) / n_ref,
                                 "label": f"r={r}",
                                 **{f"recall@{k}": float(np.mean([100.0 * np.mean(som_eval[s][r]["hits"][k]) / k for s in SOM_SEEDS]))
                                    for k in KS}} for r in RADII]}]
    for key in shown:
        runs = [x for x in proj_runs if x["key"] == key]
        pts = []
        for bi, b in enumerate(CURVE_BUDGETS):
            pts.append({"x_pct": 100.0 * b / n_ref, "label": f"{b} candidates",
                        **{f"recall@{k}": float(np.mean([x["curve"][f"recall@{k}"][bi] for x in runs])) for k in KS}})
        curve_series.append({"label": "PCA-2D" if key == "pca" else f"UMAP-2D n={key[4:]}", "color": colors[key],
                             "line": True, "marker": False, "points": pts})
    curve_series.append({"label": "K-means (1, 2, 5 clusters)", "color": "#6a4ce2", "line": False, "marker": True,
                         "points": [{"x_pct": eval_res[f"kmeans_{n}"]["cand_frac_pct"], "label": lab,
                                     **{f"recall@{k}": eval_res[f"kmeans_{n}"][f"recall@{k}"] for k in KS}}
                                    for n, lab in (("winning_cluster", "1 cluster"), ("top2_centroids", "2 clusters"),
                                                   ("top5_centroids", "5 clusters"))]})
    curve_series.append({"label": "Shuffled SOM grid, r=1", "color": "#ee7fac", "line": False, "marker": True,
                         "points": [{"x_pct": eval_res["shuffled_win_plus_8nbr"]["cand_frac_pct"], "label": "50 permutations",
                                     **{f"recall@{k}": eval_res["shuffled_win_plus_8nbr"][f"recall@{k}"] for k in KS}}]})

    som_q = [s["query_cost"] for s in soms]
    cost_rows = [{
        "label": f"SOM ({len(SOM_SEEDS)} seeds)",
        "build": fmt_spread([s["train_s"] for s in soms]) + " (engine-reported training)",
        "queries": fmt_spread([c["transform_s"] for c in som_q], digits=3),
        "first_call": "none (compiled C++)",
        "rss": fmt_spread([s["peak_rss_mb"] for s in soms if s["peak_rss_mb"]], "MiB", 1) + " train · "
               + fmt_spread([c["peak_rss_mib"] for c in som_q], "MiB", 0) + " queries",
        "scope": "train: native sparse-bsom process (VmHWM, Linux); queries: FrozenProjector in a Python worker process",
    }, {
        "label": "PCA-2D",
        "build": fmt_spread([pca["cost"]["fit_s"]]) + " (exact SVD + reference coordinates)",
        "queries": fmt_spread([pca["cost"]["transform_s"]], digits=4),
        "first_call": "none",
        "rss": fmt_spread([pca["cost"]["peak_rss_mib"]], "MiB", 0),
        "scope": "Python worker process (numpy dense float64 matrix, SVD)",
    }]
    for nn in UMAP_NEIGHBORS:
        cs = [x["cost"] for x in proj_runs if x["key"] == f"umap{nn}"]
        cost_rows.append({
            "label": f"UMAP-2D n_neighbors={nn} ({len(cs)} seeds)",
            "build": fmt_spread([c["fit_s"] for c in cs]) + " (fit)",
            "queries": fmt_spread([c["transform_s"] for c in cs]) + " (transform)",
            "first_call": (fmt_spread([c["warmup_s"] for c in cs]) + f" per process: fit on {projections.WARMUP_ROWS[0]} and "
                           f"transform of {projections.WARMUP_ROWS[1]} synthetic rows, "
                           "including numba compilation or cache loading"),
            "rss": fmt_spread([c["peak_rss_mib"] for c in cs], "MiB", 0),
            "scope": "Python worker process; one thread (a fixed random_state makes UMAP sequential)",
        })
    machine = f"{platform.system()} {platform.machine()}, {os.cpu_count()} CPUs"
    protocol_html = (
        f"<strong>{n_ref}</strong> reference molecules fit every view; the <strong>{len(qry_idx)}</strong> held-out queries are only "
        f"mapped afterwards (SOM: winning unit; PCA: reference mean and axes; UMAP: <code>transform</code>) and are the only ones scored. "
        f"For each query and SOM radius r, the SOM candidates are the references in the cells within Chebyshev distance r of its "
        f"winning cell on the torus (each cell once); PCA and UMAP then get <strong>the same number of candidates for that query</strong>, "
        f"its nearest references in their 2D view (distance ties broken by reference order). Recall@k: share of the k most similar references "
        f"(Morgan fingerprints, Tanimoto similarity, compared with all {n_ref} references) among the candidates; references tied with the k-th share the places left by the strictly more similar ones. "
        f"The SOM trains with the Euclidean distance on the fingerprints, UMAP with the Jaccard distance (1 − Tanimoto): the results "
        f"compare these complete configurations. Values: mean [min–max] over the seeds listed in the last column; the protocol "
        f"(SOM seeds {', '.join(map(str, SOM_SEEDS))}; UMAP min_dist 0.1, n_neighbors {' and '.join(map(str, UMAP_NEIGHBORS))}, "
        f"seeds {', '.join(map(str, UMAP_SEEDS))}) was fixed before the runs and every configuration is reported.")
    cost_note_html = (
        f"Measured on {esc_html(machine)} with {args.threads} thread(s) for the native engine, BLAS and numba. Each column has "
        f"its own scope. <strong>Training</strong>: fitting each view on the {n_ref} references. <strong>Projection</strong>: "
        f"placing the {len(qry_idx)} held-out queries in one batch (SOM: winning cell; PCA: the fitted axes; UMAP: "
        "<code>transform</code>). Generating the candidates, computing the Tanimoto similarities and selecting the k most similar "
        "belong to the evaluation and are not timed here. <strong>This page</strong> reads coordinates, cells and similarity lists "
        "computed when it was built: selecting a molecule projects nothing; the page only recomputes that molecule's candidates "
        f"and their Tanimoto scores. <strong>Warm-up</strong>: before its timed fit, each UMAP process fits {projections.WARMUP_ROWS[0]} and transforms "
        f"{projections.WARMUP_ROWS[1]} synthetic rows; this covers numba compilation (or loading it from numba's cache) and also that algorithmic work. "
        "The SOM and PCA have no such step. <strong>Peak RSS</strong>: the SOM training figure is the native sparse-bsom process "
        "alone, which reads its input from a file; every other figure is a whole Python process (interpreter, libraries, "
        "fingerprints and method). The SOM learns with the Euclidean distance on the fingerprints, UMAP with the Jaccard distance, "
        "whose complement is the Tanimoto similarity used for scoring: these costs and results describe these complete "
        "configurations, not a general ranking of the methods.")
    controls = [
        ("SOM: winning cell alone", "bsom_winning_cell"),
        ("SOM: winning + 4 orthogonal neighbors", "bsom_win_plus_4nbr"),
        ("SOM: winning + 8 neighbors (r=1)", "bsom_win_plus_8nbr"),
        ("Shuffled grid: winning + 4 neighbors (50× avg)", "shuffled_win_plus_4nbr"),
        ("Shuffled grid: winning + 8 neighbors (50× avg)", "shuffled_win_plus_8nbr"),
        ("K-means (K=180): winning cluster", "kmeans_winning_cluster"),
        ("K-means (K=180): 2 nearest centroids", "kmeans_top2_centroids"),
        ("K-means (K=180): 5 nearest centroids", "kmeans_top5_centroids"),
        ("PCA-2D quantile grid (12×15, not a neighbor search in the PCA cloud): winning + 8 neighbors",
         "pca2d_quantile_grid_win_plus_8nbr"),
    ]

    git = bench.git_revision(HERE)
    engine = bench.engine_provenance()
    bsom_bin = REPO_ROOT / "build" / "sparse-bsom"
    script_files = {p.name: sha256_file(p) for p in sorted(HERE.glob("*.py"))}
    versions = {"python": platform.python_version(), "numpy": np.__version__, "scipy": __import__("scipy").__version__,
                "rdkit": RDKIT_VERSION, "sparse_som": engine["version"]}
    from importlib import metadata
    for dist in ("umap-learn", "pynndescent", "numba", "llvmlite", "scikit-learn"):
        try:
            versions[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            versions[dist] = None
    fp_hash = hashlib.sha256()
    for X in (X_ref, X_qry):
        fp_hash.update(X.indptr.astype(np.int64).tobytes())
        fp_hash.update(X.indices.astype(np.int64).tobytes())
    data_info = {
        "tsv_file": TSV_PATH.name, "tsv_sha256": tsv_sha,
        "fingerprint": f"Morgan bit fingerprint, radius={FP_RADIUS}, fpSize={FP_BITS}",
        "split": f"80/20 deterministic after deduplication (seed={SPLIT_SEED})",
        "n_reference": int(n_ref), "n_queries": int(len(qry_idx)),
        "reference_ids_sha256": sha256_text("\n".join(records[int(i)]["chembl_id"] for i in ref_idx)),
        "query_ids_sha256": sha256_text("\n".join(records[int(i)]["chembl_id"] for i in qry_idx)),
        "fingerprints_sha256": fp_hash.hexdigest(),
    }
    provenance = {
        "script": {"git": git, "files_sha256": script_files},
        "engine": engine,
        "native_cli": {"path": str(bsom_bin.relative_to(REPO_ROOT)), "sha256": sha256_file(bsom_bin),
                       "built_from": "src/ of the checkout above (make -C src mk-bsom before training)"},
    }
    provenance_html = (
        f"Source: <strong>{chembl_meta['chembl_db_version']}</strong> (released {chembl_meta['chembl_release_date']}, CC BY-SA 3.0), "
        f"small molecules with max_phase ≥ 3; TSV SHA-256 <code>{tsv_sha[:16]}…</code>; split and fingerprint hashes, versions, "
        f"threads and the full results are in <a href=\"comparison.json\"><code>comparison.json</code></a>. Script commit "
        f"<code>{(git or {}).get('commit', 'unknown')[:12]}</code>{' (modified)' if git and git['dirty'] else ''}; "
        f"sparse_som {esc_html(engine['version'])} ({esc_html(engine['commit'] or engine['commit_status'])}). "
        "Regenerate with <code>python3 demo/molecular-atlas/build_atlas.py</code>. The molecule data and drawings are derived "
        "from ChEMBL (EMBL-EBI) and licensed under <a href=\"https://creativecommons.org/licenses/by-sa/3.0/\">CC BY-SA 3.0</a>; "
        "sparse-som is licensed under the GPLv3.")

    meta = {
        "chembl_db_version": chembl_meta["chembl_db_version"],
        "chembl_release_date": chembl_meta["chembl_release_date"],
        "attribution": "ChEMBL (EMBL-EBI), licensed under CC BY-SA 3.0",
        "selection_rule": "molecule_type='Small molecule', max_phase >= 3, non-null canonical_smiles, ordered by molecule_chembl_id",
        "tsv_file": TSV_PATH.name,
        "tsv_sha256": tsv_sha,
        "rdkit_version": RDKIT_VERSION,
        "standardization": "LargestFragmentChooser -> Uncharger -> SanitizeMol -> canonical isomeric SMILES; filter 6<=heavy<=80, MW<=1000; deduplicate keeping the first ChEMBL ID in string order",
        "standardization_stats": std_stats,
        "fingerprint": f"Morgan bit fingerprint, radius={FP_RADIUS}, fpSize={FP_BITS}, CSR",
        "split": f"80/20 deterministic after deduplication (seed={SPLIT_SEED})",
        "n_reference": int(n_ref),
        "n_queries": int(len(qry_idx)),
        "grid": f"{GRID_H}x{GRID_W} toroidal RECT ({N_UNITS} units)",
        "toroidal": TOROIDAL,
        "init_method": "native sparse-bsom -I -S (distinct training observations sampled without replacement)",
        "seed": som0["seed"],
        "epochs": EPOCHS,
        "r0": R0,
        "rN": RN,
        "std": STD_COEFF,
        "threads": args.threads,
        "train_time_s": round(som0["train_s"], 3),
        "wall_time_s": round(som0["wall_s"], 3),
        "peak_rss_mb": round(som0["peak_rss_mb"], 1) if som0["peak_rss_mb"] is not None else None,
        "peak_rss_scope": "sparse-bsom process only (VmHWM)",
        "machine": machine,
        "occupied_cells": som0["occupied"],
        "ref_qe": round(som0["ref_qe"], 4),
        "ref_te": round(som0["ref_te"], 4),
        "heldout_qe": round(som0["qry_qe"], 4),
        "heldout_te": round(som0["qry_te"], 4),
        "diagnostics": diagnostics,
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "evaluation": eval_res}, f, indent=2)
        f.write("\n")

    comparison = {
        "protocol": {
            "views": "SOM (native BSom, Euclidean training), PCA-2D (exact SVD of the centered references), "
                     "UMAP-2D (umap-learn, Jaccard distance = 1 - Tanimoto on the binary fingerprints)",
            "fit": "references only; queries mapped afterwards (SOM BMU, PCA mean and axes, UMAP transform)",
            "candidates": "SOM: references in the cells within Chebyshev distance r of the query's cell on the torus, each cell once; "
                          "PCA/UMAP: the B nearest references in 2D (squared Euclidean distance on coordinates rounded to "
                          f"{COORD_DECIMALS} decimals, ties by reference order), B = the SOM candidate count of the same query and radius",
            "recall": "recall@k with ties at the k-th similarity sharing the remaining places (retrieval_metrics.py)",
            "aggregation": "SOM: one value per SOM seed; PCA: one value per SOM budget vector; UMAP: per UMAP seed, the mean over the "
                           "SOM budget vectors; tables give mean, min and max of these values",
            "ks": list(KS), "radii": list(RADII), "som_seeds": list(SOM_SEEDS),
            "umap": {**projections.UMAP_FIXED,
                     "n_neighbors": list(UMAP_NEIGHBORS), "seeds": list(UMAP_SEEDS)},
            "som": {"grid": f"{GRID_H}x{GRID_W}", "topology": "RECT", "toroidal": TOROIDAL, "epochs": EPOCHS,
                    "r0": R0, "rN": RN, "std": STD_COEFF, "init": "native -I -S <seed>"},
            "curve_budgets": list(CURVE_BUDGETS), "coordinate_decimals": COORD_DECIMALS,
            "displayed": {"som_seed": som0["seed"], "umap_seed": UMAP_SEEDS[0]},
        },
        "data": data_info,
        "environment": {"machine": machine, "platform": platform.platform(), "threads": args.threads,
                        "worker_thread_env": {v: str(args.threads) for v in THREAD_ENV},
                        "build_process_threads": bench.thread_settings(), "versions": versions},
        "provenance": provenance,
        "som_runs": [{"seed": s["seed"], "train_s": round(s["train_s"], 3), "wall_s": round(s["wall_s"], 3),
                      "train_peak_rss_mib": round(s["peak_rss_mb"], 1) if s["peak_rss_mb"] else None,
                      "occupied_cells": s["occupied"], "heldout_qe": round(s["qry_qe"], 4), "heldout_te": round(s["qry_te"], 4),
                      "query_projection": s["query_cost"]} for s in soms],
        "projection_runs": [{"view": r["key"], "n_neighbors": r["n_neighbors"], "seed": r["seed"], "cost": r["cost"]}
                            for r in proj_runs],
        "results": {"table": table, "paired_with_reference_som": paired, "per_run": per_run,
                    "curve": curve_series},
        "build_seconds": None,
    }

    payload_results = {
        "n_reference": int(n_ref), "n_queries": int(len(qry_idx)), "reference_som_seed": som0["seed"],
        "protocol_html": protocol_html, "table": table,
        "curve": {"x_min_pct": round(100.0 / n_ref, 3), "series": curve_series},
        "cost": cost_rows, "cost_note_html": cost_note_html,
        "controls": [{"label": lab, **eval_res[key]} for lab, key in controls],
        "provenance_html": provenance_html,
        "color_scales": {"mw": mw_scale},
    }
    page_meta = {
        "catalogue": (f"{len(order):,} small molecules from {chembl_meta['chembl_db_version']} that reached clinical phase 3 or "
                      "later, after standardization and deduplication — a small clinical subset, not all of ChEMBL. The benchmark "
                      f"splits them into {n_ref:,} reference molecules and {len(qry_idx):,} held-out queries."),
        "fingerprint": (f"Morgan fingerprint, radius {FP_RADIUS}, {FP_BITS} bits, binary; stereochemistry (chirality) not encoded, "
                        "so two stereoisomers can have identical fingerprints"),
        "metric": ("Tanimoto similarity of the fingerprints: bits set in both / bits set in either, from 0 to 1. It is not a "
                   "percentage of shared structure."),
        "som": (f"{GRID_H}×{GRID_W} toroidal sparse-som BSom, trained with the Euclidean distance on the {n_ref:,} reference "
                "fingerprints; each cell's prototype is a learned vector of numbers, not a molecule"),
        "projections": (f"PCA-2D and UMAP-2D (Jaccard distance, n_neighbors {' or '.join(map(str, UMAP_NEIGHBORS))}) fit on the "
                        f"{n_ref:,} references; the held-out queries are placed afterwards. All coordinates are computed when the "
                        "page is built: selecting a molecule projects nothing."),
        "fp_bits": FP_BITS,
        "default_radius": DEFAULT_RADIUS, "default_views": ["som", f"umap{UMAP_NEIGHBORS[0]}"],
        "default_molecule": DEFAULT_MOLECULE,
    }
    payload = atlas_page.build_payload(
        meta=page_meta, grid={"height": GRID_H, "width": GRID_W}, ks=KS, radii=RADII, mols=mols,
        fingerprints=[records[int(i)]["on_bits"] for i in order],
        som_units=np.concatenate([som0["ref_units"], som0["qry_units"]]), umat=umat.ravel(),
        views=views, nbrs=nbrs, check=check, results=payload_results)
    bad = atlas_page.verify_payload(payload)
    if bad:
        raise RuntimeError(f"{bad} query scores recomputed from the page data differ from the evaluation")
    html_text = atlas_page.build_html(payload)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    mol_dir = args.out / "mol"
    mol_dir.mkdir(parents=True, exist_ok=True)
    svg_bytes = 0
    for ridx in order:
        rec = records[int(ridx)]
        svg = render_mol_svg(rec["smiles"])
        svg_bytes += len(svg)
        (mol_dir / f"{rec['chembl_id']}.svg").write_text(svg, encoding="utf-8")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_text)

    comparison["build_seconds"] = round(time.perf_counter() - t_build, 1)
    comparison["page"] = {"index_html_bytes": len(html_text.encode("utf-8")), "molecule_svgs": len(order),
                          "molecule_svg_bytes": svg_bytes}
    with open(COMPARISON_PATH, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=1)
        f.write("\n")

    print(f"\nWrote {METRICS_PATH.name}, {COMPARISON_PATH.name}, {html_path} ({len(html_text)/1024:.1f} KiB) "
          f"and {len(order)} drawings ({svg_bytes/1024/1024:.1f} MiB) in {mol_dir}")
    for row in table:
        print(f"r={row['radius']} {row['label']:<32} cands {row['candidates']['mean']:7.1f}  " +
              "  ".join(f"R@{k} {row[f'recall@{k}']['mean']:6.2f}" for k in KS))


def esc_html(s) -> str:
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;"))


if __name__ == "__main__":
    main()
