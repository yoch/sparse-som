"""RDKit oracle for the browser check of the atlas page.

    python check_oracle.py <output directory of browser_check.js>

browser_check.js records what the page displays: the most similar references
of a molecule, the candidates of each view in the order shown, with the
Tanimoto similarity the page computed from its exported on-bits. This script
recomputes every one of these similarities with RDKit, from the standardized
SMILES re-parsed (not from the exported bits), with RDKit's own bit vectors
and Tanimoto, and checks:

- each similarity shown equals RDKit's;
- each list is in decreasing RDKit similarity, ties in catalogue order;
- the most similar references are exactly RDKit's top k over all the
  references, the molecule itself excluded, ties at the k-th score included;
- the two candidates outside the top 10 picked by the browser check have
  different RDKit similarities, listed in decreasing order;
- the TPSA and H-bond donor and acceptor counts of every molecule equal
  RDKit's rdMolDescriptors values on the re-parsed SMILES.
"""

import json
import sys
from pathlib import Path

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

import build_atlas


def main(out_dir: Path) -> int:
    rep = json.loads((out_dir / "browser_check.json").read_text())
    records, _ = build_atlas.load_and_standardize(build_atlas.TSV_PATH)
    by_id = {r["chembl_id"]: r for r in records}
    ids, n_ref = rep["ids"], rep["n_ref"]
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=build_atlas.FP_RADIUS, fpSize=build_atlas.FP_BITS)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(by_id[i]["smiles"])) for i in ids]
    bad = []

    def expect(ok, what):
        print(("ok   " if ok else "FAIL ") + what)
        if not ok:
            bad.append(what)

    expect(all(fps[t].GetNumOnBits() == by_id[i]["n_bits"] for t, i in enumerate(ids)),
           "re-parsed SMILES give the fingerprints of the build (bit counts)")

    def ordered(i, js):
        return sorted(js, key=lambda j: (-DataStructs.TanimotoSimilarity(fps[i], fps[j]), j))

    order = rep["checks"]["order"]
    i = ids.index(order["query"])
    for key, pairs in order["full"].items():
        js = [j for j, _ in pairs]
        sims = [DataStructs.TanimotoSimilarity(fps[i], fps[j]) for j in js]
        expect(all(abs(s - p) <= 1e-12 for s, (_, p) in zip(sims, pairs)),
               f"{key}: the {len(js)} candidate scores of {order['query']} equal RDKit's")
        expect(js == ordered(i, js), f"{key}: candidate order = decreasing RDKit Tanimoto, ties by catalogue order")
        shown = [j for j, _ in order["candidates"][key]]
        expect(shown == js[:len(shown)], f"{key}: the page shows the first {len(shown)} of that order")
    hi, lo = order["pick"]["hi"], order["pick"]["lo"]
    s_hi, s_lo = (DataStructs.TanimotoSimilarity(fps[i], fps[j]) for j in (hi, lo))
    print(f"     outside the top 10: {ids[hi]} {s_hi:.4f} (catalogue index {hi}) and {ids[lo]} {s_lo:.4f} (index {lo})")
    expect(s_hi > s_lo, "the two candidates outside the top 10 differ, the first more similar by RDKit")

    for name in ("imatinib", "order"):
        c = rep["checks"][name]
        q = c["selected"] if name == "imatinib" else i
        sims = DataStructs.BulkTanimotoSimilarity(fps[q], fps[:n_ref])
        cand = [(s, j) for j, s in enumerate(sims) if j != q]
        cand.sort(key=lambda x: (-x[0], x[1]))
        k = 10
        kth = cand[k - 1][0]
        want = [j for s, j in cand if s >= kth]
        got = [r["mol"] for r in c["similar"]]
        expect(got == want, f"{ids[q]}: the {len(got)} most similar references = RDKit's exhaustive top {k} with ties")
        expect(all(abs(round(sims[r["mol"]], 3) - r["sim"]) < 1e-9 for r in c["similar"]),
               f"{ids[q]}: displayed scores = RDKit's, rounded to 3 decimals")
    d = rep.get("descriptors")
    expect(d is not None, "the browser check recorded the descriptors")
    if d:
        mols = [Chem.MolFromSmiles(by_id[i]["smiles"]) for i in ids]
        for name, fn in (("tpsa", lambda m: round(rdMolDescriptors.CalcTPSA(m), 1)),
                         ("hbd", rdMolDescriptors.CalcNumHBD), ("hba", rdMolDescriptors.CalcNumHBA)):
            diff = sum(abs(d[name][t] - fn(m)) > 1e-9 for t, m in enumerate(mols))
            expect(diff == 0, f"{name}: the page's {len(mols)} values equal RDKit's ({diff} differ)")
    print(f"{len(bad)} oracle check(s) failed" if bad else "all oracle checks passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1] if len(sys.argv) > 1 else ".")))
