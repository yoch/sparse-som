#!/usr/bin/env python3
"""Build the exact similarity search demo: a static page, its catalogue and drawings.

    python3 demo/molecular-search/build_search.py --out _site/molecular-search

The catalogue is the historical profile of the molecular atlas (the shared
module ../molecular-common/molecules.py): the 3,073 standardized ChEMBL_37
clinical small molecules and their Morgan fingerprints. The build computes no
similarity: it writes the on-bits of every fingerprint, and the page compares
the selected molecule with every other molecule of the catalogue. It needs
RDKit and numpy only; no SOM, UMAP or sparse-som.

Output: index.html, search_core.js, lazy_load.js, catalogue.js (the data, loaded by a script
tag so that the page also opens from the file system), smiles.js (the source
and standardized SMILES, loaded when the card asks for them), mol/<ChEMBL ID>.svg
and build_info.json (the preparation times and the sizes of what was written).

With ``--profile exploratory-v1`` (experiments/EXPLORATORY.md), the catalogue
adds the targeted series fetched by experiments/fetch_exploratory.py to the
historical profile, and activities.js holds their activity rows in context.
Drawings of the historical molecules are then taken from ../mol/.
"""

import argparse
import base64
import csv
import gzip
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "molecular-common"))
import molecules as mol  # noqa: E402

EXPERIMENTS = HERE / "experiments"
PAGE = HERE / "search_page.html"
CORE = HERE / "search_core.js"
LAZY = HERE / "lazy_load.js"


def encode_on_bits(records) -> str:
    flat = []
    for r in records:
        b = r["on_bits"]
        if any(x >= y for x, y in zip(b, b[1:])) or (b and not 0 <= b[0] <= b[-1] < mol.FP_BITS):
            raise ValueError(f"{r['chembl_id']}: on-bits must increase within [0, {mol.FP_BITS})")
        flat.extend(b)
    return base64.b64encode(np.asarray(flat, dtype="<u2").tobytes()).decode("ascii")


def exploratory_records(historical, seen):
    """The series molecules of exploratory-v1 added to the historical records.

    Returns the new records (in ChEMBL ID order), the series of every record by
    ChEMBL ID, the activity rows by kept ChEMBL ID, and counts."""
    rows = {}
    with open(EXPERIMENTS / "exploratory_v1_series.tsv", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            e = rows.setdefault(r["chembl_id"], {**r, "series": []})
            e["series"].append(r["series"])
    hist_ids = {r["chembl_id"] for r in historical}
    before = {smi: rec["chembl_id"] for smi, rec in seen.items()}
    aliases_before = sum(len(rec["merged_ids"]) for rec in seen.values())
    ordered = [rows[k] for k in sorted(rows)]
    new, stats = mol.standardize_rows(ordered, seen_smiles=seen)
    # where each fetched ID ended: kept as itself, merged into a historical or a new record, or dropped
    kept_as = {}
    for rec in historical + new:
        for i in [rec["chembl_id"]] + rec["merged_ids"]:
            if i in rows:
                kept_as[i] = rec["chembl_id"]
    series = {}
    for cid, e in rows.items():
        if cid in kept_as:
            for name in e["series"]:
                if name not in series.setdefault(kept_as[cid], []):
                    series[kept_as[cid]].append(name)
    acts = {}
    with open(EXPERIMENTS / "exploratory_v1_activities.tsv", encoding="utf-8") as f:
        for a in csv.DictReader(f, delimiter="\t"):
            k = kept_as.get(a["molecule_chembl_id"])
            if k is not None:
                acts.setdefault(k, []).append([a["molecule_chembl_id"], a["target_chembl_id"], a["assay_chembl_id"],
                                               a["standard_type"], a["standard_relation"], a["standard_value"],
                                               a["standard_units"], a["pchembl_value"], a["document_chembl_id"]])
    # duplicates_removed counts the fetched rows whose structure was already in the catalogue; aliases_added
    # counts the IDs that were not yet known for it (neither the kept ID nor one of its aliases)
    counts = {"fetched_molecules": len(rows), "standardization": stats,
              "aliases_added": sum(len(rec["merged_ids"]) for rec in seen.values()) - aliases_before,
              "merged_into_historical": sum(1 for c, k in kept_as.items() if k in hist_ids),
              "added": len(new), "dropped": len(rows) - len(kept_as),
              "by_series": {n: sum(1 for e in rows.values() if n in e["series"]) for n in ("ABL1", "BACE1", "HMGCR")}}
    assert not set(before.values()) - hist_ids
    return new, series, acts, counts


def catalogue_data(records, stats, tsv_sha: str, atlas_ids, profile="historical", series=None, extra=None) -> dict:
    """The data the page reads. ``atlas_ids``: the molecules that have a position
    on the molecular atlas (the whole historical profile)."""
    ids = [r["chembl_id"] for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate ChEMBL IDs")
    hist = [r for r in records if r["chembl_id"] in atlas_ids]
    ref, qry, _ = mol.historical_split(len(hist))
    scaffolds = sorted({r["scaffold"] for r in records if r["scaffold"]})
    scaf_index = {s: t for t, s in enumerate(scaffolds)}
    n_hist = len(hist)
    catalogue = (f"{len(records):,} small molecules from {mol.CHEMBL_VERSION} that reached clinical phase 3 or later "
                 "(max_phase >= 3), after standardization and deduplication: a small clinical subset, not all of ChEMBL")
    if profile != "historical":
        catalogue = (f"{len(records):,} small molecules from {mol.CHEMBL_VERSION}: the {n_hist:,} clinical molecules of the "
                     f"historical profile and {len(records) - n_hist:,} molecules of three targeted series (ABL1, BACE1, HMGCR), "
                     "any clinical phase; exploratory profile exploratory-v1, not all of ChEMBL")
    data = {
        "meta": {
            "profile": profile,
            "catalogue": catalogue,
            "source": {"database": mol.CHEMBL_VERSION, "release_date": mol.CHEMBL_RELEASE_DATE, "license": mol.CHEMBL_LICENSE,
                       "attribution": mol.CHEMBL_ATTRIBUTION, "tsv": mol.TSV_PATH.name, "tsv_sha256": tsv_sha},
            "standardization": (f"RDKit {mol.RDKIT_VERSION}: largest fragment, uncharged, sanitized; 6 to 80 heavy atoms and "
                                "MW <= 1000; one entry per standardized SMILES (the first ChEMBL ID kept, the others listed)"),
            "counts": stats,
            "fingerprint": (f"Morgan, radius {mol.FP_RADIUS}, {mol.FP_BITS} bits, binary, chirality "
                            f"{'encoded' if mol.FP_CHIRALITY else 'not encoded'} (RDKit {mol.RDKIT_VERSION} MorganGenerator)"),
            "metric": "Tanimoto: bits set in both fingerprints / bits set in either, from 0 to 1",
            "order": "decreasing Tanimoto, compared unrounded; equal scores by increasing ChEMBL ID",
            "descriptors": (f"computed by RDKit {mol.RDKIT_VERSION} on the standardized structure, never part of the fingerprint: "
                            "TPSA = topological polar surface area (Ertl, N and O contributions), in Å²; HBD and HBA = "
                            "numbers of hydrogen-bond donors and acceptors (rdMolDescriptors.CalcNumHBD / CalcNumHBA); "
                            "scaffold = Bemis-Murcko scaffold computed by RDKit, empty for acyclic molecules"),
            "ids_sha256": mol.sha256_text("\n".join(ids)),
            "fingerprints_sha256": mol.fingerprints_sha256(records, range(len(records))),
            "historical_split": {
                "reference_ids_sha256": mol.sha256_text("\n".join(hist[int(i)]["chembl_id"] for i in ref)),
                "query_ids_sha256": mol.sha256_text("\n".join(hist[int(i)]["chembl_id"] for i in qry)),
                "fingerprints_sha256": mol.fingerprints_sha256(hist, ref, qry),
            },
            "shared_drawings": "../mol/" if profile != "historical" else None,
            "atlas": "../molecular-atlas/index.html" if profile == "historical" else "../../molecular-atlas/index.html",
        },
        "fp_bits": mol.FP_BITS,
        "ids": ids,
        "names": [r["name"] for r in records],
        "phase": [r["max_phase"] for r in records],
        "mw": [r["mw"] for r in records],
        "logp": [r["logp"] for r in records],
        "tpsa": [r["tpsa"] for r in records],
        "hbd": [r["hbd"] for r in records],
        "hba": [r["hba"] for r in records],
        "scaffold": [scaf_index[r["scaffold"]] if r["scaffold"] else -1 for r in records],
        "n_bits": [r["n_bits"] for r in records],
        "fp": encode_on_bits(records),
        # entries removed as duplicates: {kept ID: [[removed ID, its name], ...]}
        "merged": {r["chembl_id"]: [list(x) for x in zip(r["merged_ids"], r["merged_names"])]
                   for r in records if r["merged_ids"]},
        "on_atlas": [1 if i in atlas_ids else 0 for i in ids],
    }
    if series is not None:
        data["series"] = [series.get(i, []) for i in ids]
    if extra:
        data["meta"]["exploratory"] = extra
    return data


def write_script(path: Path, name: str, obj) -> int:
    text = f"window.{name} = " + json.dumps(obj, separators=(",", ":"), allow_nan=False).replace("</", "<\\/") + ";\n"
    path.write_text(text, encoding="utf-8")
    return len(text.encode("utf-8"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=HERE / "site", help="output directory (default: %(default)s)")
    ap.add_argument("--profile", choices=("historical", "exploratory-v1"), default="historical")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    tsv_sha = mol.sha256_file(mol.TSV_PATH)
    seen = {}
    with open(mol.TSV_PATH, encoding="utf-8") as f:
        records, stats = mol.standardize_rows(csv.DictReader(f, delimiter="\t"), seen_smiles=seen)
    atlas_ids = {r["chembl_id"] for r in records}
    series = acts = extra = None
    draw = records
    if args.profile == "exploratory-v1":
        new, series, acts, extra = exploratory_records(records, seen)
        extra["fetch"] = json.loads((EXPERIMENTS / "exploratory_v1_fetch.json").read_text())["series"]
        records = records + new
        draw = new
    t_std = time.perf_counter() - t0

    t = time.perf_counter()
    data = catalogue_data(records, stats, tsv_sha, atlas_ids, args.profile, series, extra)
    args.out.mkdir(parents=True, exist_ok=True)
    size = {"catalogue_js": write_script(args.out / "catalogue.js", "SEARCH_CATALOGUE", data),
            "smiles_js": write_script(args.out / "smiles.js", "SEARCH_SMILES",
                                      {"standardized": [r["smiles"] for r in records],
                                       "source": [r["source_smiles"] for r in records]})}
    if acts is not None:
        size["activities_js"] = write_script(args.out / "activities.js", "SEARCH_ACTIVITIES", acts)
    shutil.copyfile(CORE, args.out / "search_core.js")
    shutil.copyfile(LAZY, args.out / "lazy_load.js")
    shutil.copyfile(PAGE, args.out / "index.html")
    t_export = time.perf_counter() - t

    t = time.perf_counter()
    mol_dir = args.out / "mol"
    mol_dir.mkdir(exist_ok=True)
    svg_bytes = 0
    for r in draw:
        svg = mol.render_mol_svg(r["smiles"])
        svg_bytes += len(svg.encode("utf-8"))
        (mol_dir / f"{r['chembl_id']}.svg").write_text(svg, encoding="utf-8")
    t_draw = time.perf_counter() - t

    cat_bytes = (args.out / "catalogue.js").read_bytes()
    info = {
        "profile": args.profile, "molecules": len(records), "fingerprint_bits_set": sum(r["n_bits"] for r in records),
        "seconds": {"load_standardize_fingerprint": round(t_std, 2), "export": round(t_export, 3), "drawings": round(t_draw, 2)},
        "bytes": {**size, "catalogue_js_gzip": len(gzip.compress(cat_bytes, 9)),
                  "fingerprints_raw": 2 * sum(r["n_bits"] for r in records), "fingerprints_base64": len(data["fp"]),
                  "index_html": (args.out / "index.html").stat().st_size, "search_core_js": (args.out / "search_core.js").stat().st_size,
                  "drawings": svg_bytes, "drawings_count": len(draw)},
        "rdkit": mol.RDKIT_VERSION, "ids_sha256": data["meta"]["ids_sha256"],
        "historical_split": data["meta"]["historical_split"],
    }
    if extra:
        info["exploratory"] = {k: v for k, v in extra.items() if k != "fetch"}
    (args.out / "build_info.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
