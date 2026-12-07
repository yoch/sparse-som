"""Compare the historical profile with exploratory-v1, at a constant fingerprint.

    python3 demo/molecular-search/experiments/compare_exploratory.py \
        --historical-site <historical build> --exploratory-site <exploratory build>

Runs the comparison that EXPLORATORY.md fixed before the data was fetched, and
writes exploratory_v1_comparison.json next to this script. The scores come from
RDKit's BulkTanimotoSimilarity on the fingerprints of the shared module, an
implementation independent of the page's engine; the search time comes from
the page's engine (time_search.js, in Node) on the two built catalogues.
"""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from rdkit import DataStructs

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "molecular-common"))
import build_search  # noqa: E402
import molecules as mol  # noqa: E402

THRESHOLDS = (0.4, 0.6, 0.8)


def bitvects(records):
    out = []
    for r in records:
        v = DataStructs.ExplicitBitVect(mol.FP_BITS)
        for b in r["on_bits"]:
            v.SetBit(int(b))
        out.append(v)
    return out


def best_scores(fps, queries, pool):
    """For each query index, the highest score against the pool indices, the query itself excluded."""
    pool = list(pool)
    pool_fps = [fps[j] for j in pool]
    out = np.empty(len(queries))
    for t, q in enumerate(queries):
        s = np.asarray(DataStructs.BulkTanimotoSimilarity(fps[q], pool_fps))
        s[[n for n, j in enumerate(pool) if j == q]] = -1.0
        out[t] = s.max()
    return out


def summary(x):
    x = np.asarray(x)
    return {"n": int(len(x)), "quantiles": {f"q{int(p * 100):02d}": round(float(np.quantile(x, p)), 4)
                                            for p in (0.1, 0.25, 0.5, 0.75, 0.9)},
            "mean": round(float(x.mean()), 4),
            **{f"at_least_{t}": int(np.sum(x >= t)) for t in THRESHOLDS}}


def timing(site: Path):
    out = subprocess.run(["node", str(HERE / "time_search.js"), str(site), "10"], check=True, capture_output=True, text=True)
    return json.loads(out.stdout)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--historical-site", type=Path, required=True)
    ap.add_argument("--exploratory-site", type=Path, required=True)
    args = ap.parse_args(argv)

    seen = {}
    with open(mol.TSV_PATH, encoding="utf-8") as f:
        hist, _ = mol.standardize_rows(csv.DictReader(f, delimiter="\t"), seen_smiles=seen)
    new, series, _, counts = build_search.exploratory_records(hist, seen)
    records = hist + new
    fps = bitvects(records)
    n_hist = len(hist)
    H = range(n_hist)
    ALL = range(len(records))

    # 1. historical molecules: best score in each profile
    before = best_scores(fps, list(H), H)
    after = best_scores(fps, list(H), ALL)
    gained = after > before
    hist_part = {"before": summary(before), "after": summary(after),
                 "best_score_higher_after": int(gained.sum()),
                 "best_score_equal": int(np.sum(after == before)),
                 "crossing": {str(t): int(np.sum((before < t) & (after >= t))) for t in THRESHOLDS}}

    # 2. series molecules: as outside queries of the historical profile, then within exploratory-v1
    pos = {r["chembl_id"]: i for i, r in enumerate(records)}
    per_series = {}
    for name in ("ABL1", "BACE1", "HMGCR"):
        members = sorted(pos[c] for c, s in series.items() if name in s)
        added = [i for i in members if i >= n_hist]
        in_hist = [i for i in members if i < n_hist]
        entry = {"members": len(members), "added": len(added), "already_historical": len(in_hist),
                 "already_historical_ids": [records[i]["chembl_id"] for i in in_hist]}
        if added:
            a_before = best_scores(fps, added, H)
            a_after = best_scores(fps, added, ALL)
            same_series_best = 0
            for q in added:
                s = np.asarray(DataStructs.BulkTanimotoSimilarity(fps[q], fps))
                s[q] = -1.0
                j = int(np.argmax(s))
                same_series_best += name in series.get(records[j]["chembl_id"], [])
            entry.update({"best_in_historical": summary(a_before), "best_in_exploratory": summary(a_after),
                          "best_is_same_series": same_series_best})
        per_series[name] = entry

    t_hist, t_expl = timing(args.historical_site), timing(args.exploratory_site)
    info = {s: json.loads((p / "build_info.json").read_text()) for s, p in
            (("historical", args.historical_site), ("exploratory", args.exploratory_site))}
    out = {
        "fingerprint": f"Morgan r{mol.FP_RADIUS}, {mol.FP_BITS} bits, chirality {mol.FP_CHIRALITY}; Tanimoto (RDKit BulkTanimotoSimilarity)",
        "rdkit": mol.RDKIT_VERSION,
        "profiles": {"historical": n_hist, "exploratory-v1": len(records)},
        "exploratory_counts": counts,
        "historical_molecules": hist_part,
        "series": per_series,
        "cost": {"search_engine_node": {"historical": t_hist, "exploratory-v1": t_expl},
                 "bytes": {s: {k: info[s]["bytes"][k] for k in ("catalogue_js", "catalogue_js_gzip", "smiles_js", "fingerprints_raw")
                               if k in info[s]["bytes"]} for s in info},
                 "activities_js": info["exploratory"]["bytes"].get("activities_js"),
                 "new_drawings": info["exploratory"]["bytes"]["drawings_count"]},
    }
    (HERE / "exploratory_v1_comparison.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
