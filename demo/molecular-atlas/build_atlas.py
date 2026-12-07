#!/usr/bin/env python3
"""
Build the public, CPU-trained molecular fingerprint atlas for sparse-som (#12).

One-command regeneration (needs numpy, scipy, rdkit and the sparse_som package):
    python3 demo/molecular-atlas/build_atlas.py            # uses committed TSV if present
    python3 demo/molecular-atlas/build_atlas.py --fetch    # re-fetches from ChEMBL REST API
    python3 demo/molecular-atlas/build_atlas.py --out DIR  # writes DIR/index.html (default: here)

Pipeline:
  1. Fetch or load ChEMBL_37 small molecules with max_phase >= 3 and canonical SMILES.
  2. Standardize with RDKit (largest fragment, uncharge, canonical SMILES), filter
     6 <= heavy_atoms <= 80 and MW <= 1000, deduplicate by standardized SMILES
     (keeping the first ChEMBL ID in string order), and record SHA-256 checksum.
  3. Deterministic 80/20 split (seed=42) after deduplication into reference and
     held-out query sets.
  4. Compute 2048-bit Morgan fingerprints (radius=2) in CSR format.
  5. Train a toroidal rectangular 12x15 BSom on CPU (-n 8 -W, Euclidean training
     metric, data-sampled initial codebook, 40 epochs, linear cooling r0=6.0 -> rN=0.5, std=0.3).
     BMUs, quantization and topographic errors come from sparse_som.FrozenProjector.
  6. Evaluate exact binary Tanimoto recall@1/5/10 and candidate counts on held-out
     queries for: winning cell alone, winning + 4 orthogonal neighbors, winning + 8
     Moore neighbors, shuffled-grid baseline (50 permutations), K-means (K=180) and a
     PCA-2D grid. With ties at the k-th similarity, the tied molecules share the
     places left by the strictly more similar ones.
  7. Render RDKit 2D SVG drawings for up to 3 closest exemplars per occupied cell
     and emit a self-contained static HTML demo (index.html, not committed: the
     GitHub Pages workflow builds it) and summary metrics (metrics.json).
"""

import argparse
import csv
import hashlib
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

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
TSV_PATH = HERE / "chembl37_phase3_small_molecules.tsv"
METRICS_PATH = HERE / "metrics.json"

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
    bsom_bin = REPO_ROOT / "build" / "sparse-bsom"
    if not bsom_bin.exists():
        subprocess.run(["make", "-C", str(REPO_ROOT / "src"), "mk-bsom"], check=True)
    return bsom_bin


def train_bsom_cpu(X_ref: sp.csr_matrix, threads: int):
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
            "-S", str(SPLIT_SEED),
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
                                km_centroids: np.ndarray, H: int, W: int):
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

    # 6. PCA-2D quantile 12x15 grid (not toroidal): winning cell + 8 neighbors
    X_ref_d = X_ref.toarray().astype(np.float64)
    mu = X_ref_d.mean(axis=0, keepdims=True)
    Xc = X_ref_d - mu
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    Z_ref = Xc @ vt[:2].T
    Z_qry = (X_qry.toarray().astype(np.float64) - mu) @ vt[:2].T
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
        "pca2d_win_plus_8nbr": pca_nbr8,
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


def build_html(atlas_payload: dict) -> str:
    data_json = json.dumps(atlas_payload, separators=(",", ":"))
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>sparse-som · Molecular Fingerprint Atlas (ChEMBL_37)</title>
<style>
  :root {{
    --bg: #f7f8fa; --surface: #ffffff; --border: #e2e6ee; --text: #1c2430;
    --muted: #5a6577; --accent: #2563eb; --accent-soft: #dbeafe; --nbr: #f59e0b;
    --empty-bg: repeating-linear-gradient(45deg, #f1f3f7, #f1f3f7 5px, #e5e9f0 5px, #e5e9f0 10px);
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         background: var(--bg); color: var(--text); line-height: 1.45; }}
  header {{ background: var(--surface); border-bottom: 1px solid var(--border); padding: 18px 24px; }}
  header h1 {{ margin: 0 0 6px; font-size: 1.35rem; }}
  header p {{ margin: 0; color: var(--muted); font-size: 0.92rem; max-width: 980px; }}
  .badges {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }}
  .badge {{ background: #eef2ff; color: #1e40af; padding: 3px 9px; border-radius: 999px;
            font-size: 0.78rem; font-weight: 600; }}
  main {{ display: grid; grid-template-columns: minmax(340px, 560px) 1fr; gap: 20px;
          max-width: 1400px; margin: 20px auto; padding: 0 20px 32px; }}
  @media (max-width: 960px) {{ main {{ grid-template-columns: 1fr; }} }}
  .card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
           padding: 16px; box-shadow: 0 1px 2px rgba(0,0,0,0.03); }}
  .toolbar {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 12px; }}
  .toolbar label {{ font-size: 0.82rem; color: var(--muted); font-weight: 600; }}
  .toolbar select, .toolbar input {{
    padding: 6px 10px; border: 1px solid var(--border); border-radius: 6px;
    font-size: 0.85rem; background: #fff; color: var(--text);
  }}
  .toolbar input {{ flex: 1; min-width: 160px; }}
  .grid {{ display: grid; gap: 3px; width: 100%; aspect-ratio: 15 / 12; user-select: none; }}
  .cell {{ border-radius: 4px; border: 1px solid rgba(0,0,0,0.08); cursor: pointer;
           display: flex; align-items: center; justify-content: center;
           font-size: 0.7rem; font-weight: 600; transition: transform 0.08s; position: relative; }}
  .cell:hover {{ transform: scale(1.08); z-index: 3; }}
  .cell.empty {{ background: var(--empty-bg) !important; color: #8c96a8; border-style: dashed; }}
  .cell.selected {{ outline: 2.5px solid #111827; z-index: 4; transform: scale(1.06); }}
  .cell.neighbor {{ outline: 2px solid var(--nbr); z-index: 2; }}
  .legend {{ display: flex; justify-content: space-between; align-items: center;
             margin-top: 10px; font-size: 0.78rem; color: var(--muted); }}
  .legend-bar {{ flex: 1; height: 8px; margin: 0 10px; border-radius: 4px;
                 background: linear-gradient(90deg, #eff6ff, #60a5fa, #1d4ed8); }}
  .cell-header {{ display: flex; justify-content: space-between; align-items: flex-start;
                  gap: 12px; flex-wrap: wrap; border-bottom: 1px solid var(--border);
                  padding-bottom: 12px; margin-bottom: 12px; }}
  .cell-header h2 {{ margin: 0; font-size: 1.15rem; }}
  .cell-meta {{ font-size: 0.83rem; color: var(--muted); margin-top: 3px; }}
  .nav-pad {{ display: grid; grid-template-columns: repeat(3, 30px); gap: 3px; }}
  .nav-btn {{ width: 30px; height: 28px; border: 1px solid var(--border); border-radius: 5px;
              background: #fff; cursor: pointer; font-size: 0.8rem; color: var(--text); }}
  .nav-btn:hover:not(:disabled) {{ background: var(--accent-soft); border-color: var(--accent); }}
  .nav-btn:disabled {{ opacity: 0.3; cursor: default; }}
  .mol-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 12px; }}
  .mol-card {{ border: 1px solid var(--border); border-radius: 8px; padding: 10px; background: #fcfdff; }}
  .mol-svg {{ display: flex; justify-content: center; align-items: center; min-height: 145px; }}
  .mol-svg svg {{ max-width: 100%; height: auto; }}
  .mol-name {{ font-weight: 600; font-size: 0.86rem; margin-top: 4px; white-space: nowrap;
               overflow: hidden; text-overflow: ellipsis; }}
  .mol-sub {{ font-size: 0.77rem; color: var(--muted); margin-top: 2px; }}
  .mol-sub a {{ color: var(--accent); text-decoration: none; font-weight: 600; }}
  .mol-sub a:hover {{ text-decoration: underline; }}
  .nbr-strip {{ margin-top: 14px; padding-top: 12px; border-top: 1px solid var(--border); }}
  .nbr-strip h3 {{ margin: 0 0 8px; font-size: 0.9rem; }}
  .nbr-pills {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .nbr-pill {{ border: 1px solid var(--border); background: #fff; border-radius: 6px;
               padding: 5px 9px; font-size: 0.78rem; cursor: pointer; }}
  .nbr-pill:hover {{ border-color: var(--nbr); background: #fffbeb; }}
  .bench {{ max-width: 1400px; margin: 0 auto 36px; padding: 0 20px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; margin-top: 10px; }}
  th, td {{ text-align: right; padding: 7px 10px; border-bottom: 1px solid var(--border); }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ background: #f3f5f9; font-weight: 600; }}
  .note {{ font-size: 0.81rem; color: var(--muted); margin-top: 8px; }}
  .search-msg {{ font-size: 0.8rem; color: var(--muted); margin-bottom: 8px; min-height: 1.1em; }}
</style>
</head>
<body>
<header>
  <h1>Molecular Fingerprint Atlas — CPU-trained <code>sparse-som</code> (BSom)</h1>
  <p id="subtitle"></p>
  <div class="badges" id="badges"></div>
</header>

<main>
  <section class="card">
    <div class="toolbar">
      <label for="colorMode">Color:</label>
      <select id="colorMode">
        <option value="count">Occupancy (compounds)</option>
        <option value="umat">U-matrix (Euclidean neighbor dist)</option>
        <option value="phase">Mean max clinical phase</option>
        <option value="mw">Mean molecular weight</option>
      </select>
      <input id="searchBox" type="search" placeholder="Search drug name or CHEMBL ID…">
    </div>
    <div class="search-msg" id="searchMsg"></div>
    <div class="grid" id="somGrid"></div>
    <div class="legend">
      <span id="legMin">0</span>
      <div class="legend-bar"></div>
      <span id="legMax">max</span>
      <span style="margin-left:12px;">⬜ dashed = empty cell · 🟨 border = neighbors</span>
    </div>
  </section>

  <section class="card" id="detailPane"></section>
</main>

<section class="bench">
  <div class="card">
    <h2 style="margin:0 0 6px;font-size:1.1rem;">Held-Out Exact Binary Tanimoto Retrieval Evaluation</h2>
    <p class="note" id="metricSummary"></p>
    <div style="overflow-x:auto;">
      <table id="benchTable"></table>
    </div>
    <p class="note" id="provenance"></p>
  </div>
</section>

<script>
const ATLAS = {data_json};
const H = ATLAS.grid.height, W = ATLAS.grid.width;
const ESC = {{"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}};
function esc(s) {{ return String(s).replace(/[&<>"']/g, ch => ESC[ch]); }}
let selected = ATLAS.cells.findIndex(c => c.count > 0);
if (selected < 0) selected = 0;

function cellColor(val, minV, maxV) {{
  const t = maxV > minV ? Math.max(0, Math.min(1, (val - minV) / (maxV - minV))) : 0.5;
  const r = Math.round(239 + t * (29 - 239));
  const g = Math.round(246 + t * (78 - 246));
  const b = Math.round(255 + t * (216 - 255));
  return `rgb(${{r}},${{g}},${{b}})`;
}}

function textColor(val, minV, maxV) {{
  const t = maxV > minV ? (val - minV) / (maxV - minV) : 0;
  return t > 0.55 ? "#ffffff" : "#1c2430";
}}

function getNeighbors(idx) {{
  const y = Math.floor(idx / W), x = idx % W;
  const res = [];
  for (let dy = -1; dy <= 1; dy++) {{
    for (let dx = -1; dx <= 1; dx++) {{
      if (dy === 0 && dx === 0) continue;
      const ny = (y + dy + H) % H, nx = (x + dx + W) % W;
      res.push(ny * W + nx);
    }}
  }}
  return res;
}}

function renderHeader() {{
  const m = ATLAS.meta;
  document.getElementById("subtitle").textContent =
    `Interactive ${{H}}×${{W}} toroidal rectangular BSom (wrap-around edges) trained on CPU on ${{m.n_reference}} standardized ${{m.chembl_db_version}} small molecules (max phase ≥ 3, 2048-bit Morgan radius-2 fingerprints). Click any cell to inspect exemplar structures and browse neighboring chemical space.`;
  const badges = [
    `Topology: Toroidal RECT (wrap-around)`,
    `Training metric: Euclidean (BSom)`,
    `Eval metric: Exact binary Tanimoto`,
    `CPU train: ${{m.train_time_s}}s (${{m.epochs}} epochs, ${{m.threads}} threads)`,
    `sparse-bsom peak RSS: ${{m.peak_rss_mb === null ? "n/a" : m.peak_rss_mb + " MiB"}}`,
    `Occupied: ${{m.occupied_cells}}/${{H * W}} cells`,
    `RDKit ${{m.rdkit_version}}`,
  ];
  document.getElementById("badges").innerHTML = badges.map(b => `<span class="badge">${{b}}</span>`).join("");
}}

function renderGrid() {{
  const mode = document.getElementById("colorMode").value;
  const grid = document.getElementById("somGrid");
  grid.style.gridTemplateColumns = `repeat(${{W}}, 1fr)`;
  const vals = ATLAS.cells.map(c => c.count === 0 && mode !== "umat" ? null : c[mode]);
  const valid = vals.filter(v => v !== null);
  const minV = Math.min(...valid), maxV = Math.max(...valid);
  document.getElementById("legMin").textContent = mode === "count" ? minV : minV.toFixed(1);
  document.getElementById("legMax").textContent = mode === "count" ? maxV : maxV.toFixed(1);

  const nbrSet = new Set(getNeighbors(selected));
  grid.innerHTML = "";
  ATLAS.cells.forEach((c, idx) => {{
    const div = document.createElement("div");
    div.className = "cell" + (c.count === 0 ? " empty" : "") +
      (idx === selected ? " selected" : "") + (nbrSet.has(idx) ? " neighbor" : "");
    if (c.count > 0 || mode === "umat") {{
      div.style.background = cellColor(c[mode], minV, maxV);
      div.style.color = textColor(c[mode], minV, maxV);
    }}
    div.textContent = c.count > 0 ? c.count : "";
    div.title = `Cell (${{c.y}}, ${{c.x}}) — ${{c.count}} compounds, U-mat ${{c.umat.toFixed(2)}}`;
    div.onclick = () => {{ selected = idx; renderGrid(); renderDetail(); }};
    grid.appendChild(div);
  }});
}}

function renderDetail() {{
  const c = ATLAS.cells[selected];
  const pane = document.getElementById("detailPane");
  const y = c.y, x = c.x;
  const dirs = [
    [-1,-1,"↖"],[-1,0,"↑"],[-1,1,"↗"],
    [ 0,-1,"←"],[ 0,0,"●"],[ 0,1,"→"],
    [ 1,-1,"↙"],[ 1,0,"↓"],[ 1,1,"↘"],
  ];
  const navHtml = dirs.map(([dy, dx, sym]) => {{
    const ny = (y + dy + H) % H, nx = (x + dx + W) % W;
    const ok = !(dy === 0 && dx === 0);
    const wrapped = ok && (y + dy < 0 || y + dy >= H || x + dx < 0 || x + dx >= W);
    const tip = ok ? `Go to (${{ny}}, ${{nx}})${{wrapped ? " [wraps around torus]" : ""}}` : "";
    return `<button class="nav-btn" ${{ok ? `onclick="selectCell(${{ny * W + nx}})"` : "disabled"}} title="${{tip}}">${{sym}}</button>`;
  }}).join("");

  let bodyHtml = "";
  if (c.count === 0) {{
    bodyHtml = `<p class="note"><strong>Empty cell.</strong> No reference compound won this unit after training (its prototype still smoothly interpolates surrounding cells via the Gaussian neighborhood).</p>`;
  }} else {{
    const mols = c.exemplars.map(ex => `
      <div class="mol-card">
        <div class="mol-svg">${{ex.svg}}</div>
        <div class="mol-name" title="${{esc(ex.name)}}">${{esc(ex.name)}}</div>
        <div class="mol-sub">
          <a href="https://www.ebi.ac.uk/chembl/compound_report_card/${{encodeURIComponent(ex.id)}}/" target="_blank" rel="noopener">${{esc(ex.id)}}</a>
          · Phase ${{ex.phase}} · MW ${{ex.mw}} · LogP ${{ex.logp}}
        </div>
        <div class="mol-sub">Euclidean dist to prototype: ${{ex.dist.toFixed(2)}} (${{ex.n_bits}} bits)</div>
      </div>
    `).join("");
    bodyHtml = `
      <p class="note" style="margin-top:0;">Showing up to ${{c.exemplars.length}} exemplar(s) out of <strong>${{c.count}}</strong> reference compounds assigned to this cell, chosen as the <strong>closest molecules to the cell prototype in Euclidean distance</strong>.</p>
      <div class="mol-grid">${{mols}}</div>
    `;
  }}

  const nbrPills = getNeighbors(selected).map(ni => {{
    const nc = ATLAS.cells[ni];
    const exName = nc.exemplars.length ? nc.exemplars[0].name : "empty";
    return `<button class="nbr-pill" onclick="selectCell(${{ni}})">(${{nc.y}},${{nc.x}}) · ${{nc.count}} mols · ${{esc(exName)}}</button>`;
  }}).join("");

  pane.innerHTML = `
    <div class="cell-header">
      <div>
        <h2>Cell (${{y}}, ${{x}}) ${{c.count === 0 ? "· Empty" : `· ${{c.count}} compounds`}}</h2>
        <div class="cell-meta">U-matrix: ${{c.umat.toFixed(3)}} · Mean MW: ${{c.count ? c.mw.toFixed(1) : "—"}} · Mean Phase: ${{c.count ? c.phase.toFixed(2) : "—"}}</div>
      </div>
      <div class="nav-pad">${{navHtml}}</div>
    </div>
    ${{bodyHtml}}
    <div class="nbr-strip">
      <h3>Surrounding cells (click to navigate)</h3>
      <div class="nbr-pills">${{nbrPills}}</div>
    </div>
  `;
}}

window.selectCell = function(idx) {{
  selected = idx;
  renderGrid();
  renderDetail();
}};

function renderBenchmark() {{
  const ev = ATLAS.evaluation;
  const m = ATLAS.meta;
  document.getElementById("metricSummary").innerHTML =
    `Evaluated on <strong>${{ev.n_queries}}</strong> held-out query molecules against <strong>${{ev.n_reference}}</strong> reference molecules. ` +
    `Training metric: <strong>Euclidean distance</strong> on 2048-bit Morgan fingerprints (radius 2). ` +
    `Evaluation metric: <strong>exact binary Tanimoto similarity</strong> (mean true top-1 Tanimoto = ${{ev.mean_true_top1_tanimoto}}). ` +
    `Held-out QE = ${{m.heldout_qe}}, toroidal held-out TE = ${{m.heldout_te}}. ` +
    `Mean occupancy of the cells on the first/last rows and columns of the array vs the others = ${{m.diagnostics.border_mean_occupancy}} / ${{m.diagnostics.interior_mean_occupancy}} mols/cell (a control: the torus has no edge); ` +
    `intra-cell Tanimoto = ${{m.diagnostics.intra_cell_mean_tanimoto}} vs global ${{m.diagnostics.global_mean_tanimoto}}; ` +
    `Murcko scaffold +1-ring co-location = ${{m.diagnostics.murcko_ring1_pct}}%. ` +
    `Recall@k: fraction of the k nearest reference molecules (exact Tanimoto) among the candidates; the molecules tied with the k-th one share the places left by the strictly more similar ones.`;

  const rows = [
    ["Toroidal BSom — winning cell alone", ev.bsom_winning_cell],
    ["Toroidal BSom — winning + 4 orthogonal neighbors", ev.bsom_win_plus_4nbr],
    ["Toroidal BSom — winning + 8 Moore neighbors", ev.bsom_win_plus_8nbr],
    ["Shuffled grid — winning + 4 neighbors (50× avg)", ev.shuffled_win_plus_4nbr],
    ["Shuffled grid — winning + 8 neighbors (50× avg)", ev.shuffled_win_plus_8nbr],
    ["K-means (K=180) — winning cluster", ev.kmeans_winning_cluster],
    ["K-means (K=180) — 2 nearest centroids", ev.kmeans_top2_centroids],
    ["K-means (K=180) — 5 nearest centroids (larger budget)", ev.kmeans_top5_centroids],
    ["PCA-2D quantile grid (12×15) — winning + 8 neighbors", ev.pca2d_win_plus_8nbr],
  ];
  document.getElementById("benchTable").innerHTML = `
    <thead><tr>
      <th>Retrieval strategy</th><th>Mean cands</th><th>Median cands</th><th>% of library</th>
      <th>Recall@1</th><th>Recall@5</th><th>Recall@10</th>
    </tr></thead>
    <tbody>${{rows.map(([label, r]) => `
      <tr>
        <td>${{label}}</td>
        <td>${{r.mean_candidates}}</td>
        <td>${{r.median_candidates}}</td>
        <td>${{r.cand_frac_pct}}%</td>
        <td><strong>${{r["recall@1"]}}%</strong></td>
        <td>${{r["recall@5"]}}%</td>
        <td>${{r["recall@10"]}}%</td>
      </tr>`).join("")}}
    </tbody>
  `;
  document.getElementById("provenance").innerHTML =
    `Source: <strong>${{m.chembl_db_version}}</strong> (released ${{m.chembl_release_date}}, CC BY-SA 3.0), small molecules with max_phase ≥ 3. ` +
    `TSV SHA-256: <code>${{m.tsv_sha256.slice(0, 16)}}…</code>. ` +
    `Init: ${{m.init_method}} (seed ${{m.seed}}). Timings measured on ${{esc(m.machine)}}. ` +
    `Regenerate with <code>python3 demo/molecular-atlas/build_atlas.py</code>. ` +
    `The molecule data and drawings are derived from ChEMBL (EMBL-EBI) and licensed under ` +
    `<a href="https://creativecommons.org/licenses/by-sa/3.0/">CC BY-SA 3.0</a>; sparse-som is licensed under the GPLv3.`;
}}

document.getElementById("colorMode").addEventListener("change", renderGrid);
document.getElementById("searchBox").addEventListener("input", (e) => {{
  const q = e.target.value.trim().toLowerCase();
  const msg = document.getElementById("searchMsg");
  if (!q) {{ msg.textContent = ""; return; }}
  // exact ID or name first, then prefixes, then substrings
  const idx = ATLAS.search_index;
  const pick = f => idx.filter(it => f(it[0].toLowerCase()) || f(it[1].toLowerCase()));
  let hits = pick(t => t === q);
  if (!hits.length) hits = pick(t => t.startsWith(q));
  if (!hits.length) hits = pick(t => t.includes(q));
  const hit = hits[0];
  if (hit) {{
    msg.textContent = `Found ${{hit[1]}} (${{hit[0]}}) in cell (${{Math.floor(hit[2]/W)}}, ${{hit[2]%W}})` +
      (hits.length > 1 ? ` (first of ${{hits.length}} matches)` : "");
    selectCell(hit[2]);
  }} else {{
    msg.textContent = "No matching reference compound found.";
  }}
}});

renderHeader();
renderGrid();
renderDetail();
renderBenchmark();
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description="Build CPU-trained sparse-som molecular atlas (#12)")
    parser.add_argument("--fetch", action="store_true", help="Re-download ChEMBL subset from EBI REST API")
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 2, help="OpenMP threads for BSom")
    parser.add_argument("--out", type=Path, default=HERE, help="directory of the generated index.html")
    args = parser.parse_args()
    html_path = args.out / "index.html"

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

    print(f"Training {GRID_H}x{GRID_W} toroidal rectangular BSom on CPU ({args.threads} threads, {EPOCHS} epochs)...", flush=True)
    cb, train_s, wall_s, peak_rss_mb = train_bsom_cpu(X_ref, args.threads)
    rss = f"{peak_rss_mb:.1f} MiB" if peak_rss_mb is not None else "n/a"
    print(f"BSom trained in {train_s:.3f}s (wall {wall_s:.3f}s, sparse-bsom peak RSS {rss})", flush=True)

    proj = FrozenProjector(cb, topol=topology.RECT, toroidal=TOROIDAL)
    ref_bmus, ref_dsts, ref_qe, ref_te = project(proj, X_ref, cb)
    qry_bmus, qry_dsts, qry_qe, qry_te = project(proj, X_qry, cb)
    umat = compute_umatrix_rect(cb, toroidal=TOROIDAL)
    diagnostics = compute_topology_diagnostics(X_ref, ref_bmus, records, ref_idx, GRID_H, GRID_W, toroidal=TOROIDAL)
    occ_cells = int(len(np.unique(ref_bmus)))

    print("Running K-means baseline and exact binary Tanimoto retrieval evaluation...", flush=True)
    km_centroids = run_kmeans_baseline(X_ref, km_init, n_iter=EPOCHS)
    eval_res = evaluate_tanimoto_retrieval(X_ref, X_qry, ref_bmus, qry_bmus, km_centroids, GRID_H, GRID_W)

    print("Rendering RDKit 2D SVGs for cell exemplars...", flush=True)
    cells_payload = []
    search_index = []
    for u in range(N_UNITS):
        y, x = divmod(u, GRID_W)
        members = np.where(ref_bmus == u)[0]
        count = int(len(members))
        exemplars = []
        mean_mw = 0.0
        mean_phase = 0.0
        if count > 0:
            member_dists = ref_dsts[members]
            order = np.argsort(member_dists)
            mean_mw = float(np.mean([records[ref_idx[m]]["mw"] for m in members]))
            mean_phase = float(np.mean([records[ref_idx[m]]["max_phase"] for m in members]))
            for m_pos in order[:EXEMPLARS_PER_CELL]:
                m = int(members[m_pos])
                rec = records[ref_idx[m]]
                exemplars.append({
                    "id": rec["chembl_id"],
                    "name": rec["name"],
                    "phase": rec["max_phase"],
                    "mw": rec["mw"],
                    "logp": rec["logp"],
                    "n_bits": rec["n_bits"],
                    "dist": round(float(ref_dsts[m]), 3),
                    "svg": render_mol_svg(rec["smiles"]),
                })
            for m in members:
                rec = records[ref_idx[int(m)]]
                search_index.append([rec["chembl_id"], rec["name"], u])

        cells_payload.append({
            "y": y, "x": x, "count": count,
            "umat": round(float(umat[y, x]), 4),
            "mw": round(mean_mw, 1),
            "phase": round(mean_phase, 2),
            "exemplars": exemplars,
        })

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
        "seed": SPLIT_SEED,
        "epochs": EPOCHS,
        "r0": R0,
        "rN": RN,
        "std": STD_COEFF,
        "threads": args.threads,
        "train_time_s": round(train_s, 3),
        "wall_time_s": round(wall_s, 3),
        "peak_rss_mb": round(peak_rss_mb, 1) if peak_rss_mb is not None else None,
        "peak_rss_scope": "sparse-bsom process only (VmHWM)",
        "machine": f"{platform.system()} {platform.machine()}, {os.cpu_count()} CPUs",
        "occupied_cells": occ_cells,
        "ref_qe": round(ref_qe, 4),
        "ref_te": round(ref_te, 4),
        "heldout_qe": round(qry_qe, 4),
        "heldout_te": round(qry_te, 4),
        "diagnostics": diagnostics,
    }

    metrics_out = {"meta": meta, "evaluation": eval_res}
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_out, f, indent=2)

    atlas_payload = {
        "meta": meta,
        "grid": {"height": GRID_H, "width": GRID_W},
        "evaluation": eval_res,
        "cells": cells_payload,
        "search_index": search_index,
    }
    html_text = build_html(atlas_payload)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_text)

    print(f"\nWrote {METRICS_PATH} and {html_path} ({len(html_text)/1024:.1f} KiB)")
    print(json.dumps(eval_res, indent=2))


if __name__ == "__main__":
    main()
