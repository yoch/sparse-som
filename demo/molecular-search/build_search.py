#!/usr/bin/env python3
"""Build the exact similarity search demo: a static page, its catalogue and drawings.

    python3 demo/molecular-search/build_search.py --out _site/molecular-search

The catalogue is the historical profile of the molecular atlas (the shared
module ../molecular-common/molecules.py): the 3,073 standardized ChEMBL_37
clinical small molecules and their Morgan fingerprints. The build computes no
similarity: it writes the on-bits of every fingerprint, and the page compares
the selected molecule with every other molecule of the catalogue. It needs
RDKit and numpy only; no SOM, UMAP or sparse-som.

Output: index.html, search_core.js, catalogue.js (the data, loaded by a script
tag so that the page also opens from the file system), mol/<ChEMBL ID>.svg and
build_info.json (the preparation times and the sizes of what was written).
"""

import argparse
import base64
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

PAGE = HERE / "search_page.html"
CORE = HERE / "search_core.js"


def encode_on_bits(records) -> str:
    flat = []
    for r in records:
        b = r["on_bits"]
        if any(x >= y for x, y in zip(b, b[1:])) or (b and not 0 <= b[0] <= b[-1] < mol.FP_BITS):
            raise ValueError(f"{r['chembl_id']}: on-bits must increase within [0, {mol.FP_BITS})")
        flat.extend(b)
    return base64.b64encode(np.asarray(flat, dtype="<u2").tobytes()).decode("ascii")


def catalogue_data(records, stats, tsv_sha: str, atlas_ids) -> dict:
    """The data the page reads. ``atlas_ids``: the molecules that have a position
    on the molecular atlas (the whole historical profile)."""
    ids = [r["chembl_id"] for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate ChEMBL IDs")
    ref, qry, _ = mol.historical_split(len(records))
    return {
        "meta": {
            "profile": "historical",
            "catalogue": (f"{len(records):,} small molecules from {mol.CHEMBL_VERSION} that reached clinical phase 3 or later "
                          "(max_phase >= 3), after standardization and deduplication: a small clinical subset, not all of ChEMBL"),
            "source": {"database": mol.CHEMBL_VERSION, "release_date": mol.CHEMBL_RELEASE_DATE, "license": mol.CHEMBL_LICENSE,
                       "attribution": mol.CHEMBL_ATTRIBUTION, "tsv": mol.TSV_PATH.name, "tsv_sha256": tsv_sha},
            "standardization": (f"RDKit {mol.RDKIT_VERSION}: largest fragment, uncharged, sanitized; 6 to 80 heavy atoms and "
                                "MW <= 1000; one entry per standardized SMILES (the first ChEMBL ID kept, the others listed)"),
            "counts": stats,
            "fingerprint": (f"Morgan, radius {mol.FP_RADIUS}, {mol.FP_BITS} bits, binary, chirality "
                            f"{'encoded' if mol.FP_CHIRALITY else 'not encoded'} (RDKit {mol.RDKIT_VERSION} MorganGenerator)"),
            "metric": "Tanimoto: bits set in both fingerprints / bits set in either, from 0 to 1",
            "order": "decreasing Tanimoto, compared unrounded; equal scores by increasing ChEMBL ID",
            "ids_sha256": mol.sha256_text("\n".join(ids)),
            "fingerprints_sha256": mol.fingerprints_sha256(records, range(len(records))),
            "historical_split": {
                "reference_ids_sha256": mol.sha256_text("\n".join(ids[int(i)] for i in ref)),
                "query_ids_sha256": mol.sha256_text("\n".join(ids[int(i)] for i in qry)),
                "fingerprints_sha256": mol.fingerprints_sha256(records, ref, qry),
            },
        },
        "fp_bits": mol.FP_BITS,
        "ids": ids,
        "names": [r["name"] for r in records],
        "phase": [r["max_phase"] for r in records],
        "mw": [r["mw"] for r in records],
        "logp": [r["logp"] for r in records],
        "n_bits": [r["n_bits"] for r in records],
        "fp": encode_on_bits(records),
        # entries removed as duplicates: {kept ID: [[removed ID, its name], ...]}
        "merged": {r["chembl_id"]: [list(x) for x in zip(r["merged_ids"], r["merged_names"])]
                   for r in records if r["merged_ids"]},
        "on_atlas": [1 if i in atlas_ids else 0 for i in ids],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=HERE / "site", help="output directory (default: %(default)s)")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    tsv_sha = mol.sha256_file(mol.TSV_PATH)
    records, stats = mol.load_and_standardize(mol.TSV_PATH)
    t_std = time.perf_counter() - t0

    t = time.perf_counter()
    data = catalogue_data(records, stats, tsv_sha, atlas_ids={r["chembl_id"] for r in records})
    text = json.dumps(data, separators=(",", ":"), allow_nan=False)
    script = "window.SEARCH_CATALOGUE = " + text.replace("</", "<\\/") + ";\n"
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "catalogue.js").write_text(script, encoding="utf-8")
    shutil.copyfile(CORE, args.out / "search_core.js")
    shutil.copyfile(PAGE, args.out / "index.html")
    t_export = time.perf_counter() - t

    t = time.perf_counter()
    mol_dir = args.out / "mol"
    mol_dir.mkdir(exist_ok=True)
    svg_bytes = 0
    for r in records:
        svg = mol.render_mol_svg(r["smiles"])
        svg_bytes += len(svg.encode("utf-8"))
        (mol_dir / f"{r['chembl_id']}.svg").write_text(svg, encoding="utf-8")
    t_draw = time.perf_counter() - t

    fp_bytes = 2 * sum(r["n_bits"] for r in records)
    info = {
        "molecules": len(records), "fingerprint_bits_set": sum(r["n_bits"] for r in records),
        "seconds": {"load_standardize_fingerprint": round(t_std, 2), "export": round(t_export, 3), "drawings": round(t_draw, 2)},
        "bytes": {"catalogue_js": len(script.encode("utf-8")), "catalogue_js_gzip": len(gzip.compress(script.encode("utf-8"), 9)),
                  "fingerprints_raw": fp_bytes, "fingerprints_base64": len(data["fp"]),
                  "index_html": (args.out / "index.html").stat().st_size, "search_core_js": (args.out / "search_core.js").stat().st_size,
                  "drawings": svg_bytes, "drawings_count": len(records)},
        "rdkit": mol.RDKIT_VERSION, "ids_sha256": data["meta"]["ids_sha256"],
        "historical_split": data["meta"]["historical_split"],
    }
    (args.out / "build_info.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
