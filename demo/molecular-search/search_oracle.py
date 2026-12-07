"""RDKit oracle for the exact search page.

    python search_oracle.py <output directory of browser_check.js>

browser_check.js records the top 10 that the page computes for every molecule
of the catalogue. This script recomputes them with RDKit alone: fingerprints
generated from the standardized SMILES re-parsed (not from the exported bits),
RDKit's bit vectors and BulkTanimotoSimilarity, every other entry of the
catalogue eligible, ties broken by ChEMBL ID. It checks the IDs and their
order exactly and the scores to 1e-12, and reports how many searches have an
identical fingerprint among their results or a tie cut at the 10th place, on
the historical held-out queries and on the references used as queries.

It also recomputes, from the same re-parsed SMILES, the descriptors the page
shows and filters on (TPSA, H-bond donors and acceptors, through
rdMolDescriptors, and the Bemis-Murcko scaffold, through
MurckoScaffold.GetScaffoldForMol rather than the build's MurckoScaffoldSmiles),
and the filtered searches the check recorded.
"""

import json
import sys
import time
from pathlib import Path

from urllib.parse import parse_qs

from rdkit import Chem, DataStructs
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "molecular-common"))
import molecules as mol  # noqa: E402

K = 10


def main(out_dir: Path) -> int:
    rep = json.loads((out_dir / "search_check.json").read_text())
    records, _ = mol.load_and_standardize(mol.TSV_PATH)
    ids = [r["chembl_id"] for r in records]
    gen = mol.fingerprint_generator()
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(r["smiles"])) for r in records]
    ref, qry, _ = mol.historical_split(len(records))
    role = {int(i): "reference" for i in ref} | {int(i): "query" for i in qry}

    bad, worst, counts = [], 0.0, {"query": [0, 0, 0], "reference": [0, 0, 0]}
    t = time.perf_counter()
    for got in rep["all"]["results"]:
        q = got["q"]
        sims = DataStructs.BulkTanimotoSimilarity(fps[q], fps)
        order = sorted((j for j in range(len(ids)) if j != q), key=lambda j: (-sims[j], ids[j]))
        want = order[:K]
        if got["ids"] != [ids[j] for j in want]:
            bad.append(ids[q])
            continue
        worst = max(worst, max(abs(s - sims[j]) for s, j in zip(got["scores"], want)))
        tied = sum(1 for j in order[K:] if sims[j] == sims[want[-1]])
        if tied != got["tiedBeyond"]:
            bad.append(ids[q] + " (tie count)")
        c = counts[role[q]]
        c[0] += 1
        c[1] += any(fps[q] == fps[j] for j in want)
        c[2] += tied > 0
    elapsed = time.perf_counter() - t
    print(f"compared {len(rep['all']['results'])} searches with RDKit in {elapsed:.1f} s "
          "(Python loop and sorting included; not a speed reference)")
    print(f"largest score difference: {worst:.3g}")
    for r, (n, ident, ties) in counts.items():
        label = "held-out queries" if r == "query" else "references"
        print(f"  {label} of the atlas as queries: {n}, with an identical fingerprint among the top {K}: "
              f"{ident}, with a tie cut at the {K}th place: {ties}")
    # the reference point quoted in the documentation: 615 queries against 2,458 references
    t = time.perf_counter()
    ref_fps = [fps[int(i)] for i in ref]
    for i in qry:
        DataStructs.BulkTanimotoSimilarity(fps[int(i)], ref_fps)
    print(f"RDKit BulkTanimotoSimilarity, {len(qry)} queries x {len(ref)} references: {time.perf_counter() - t:.2f} s")
    # descriptors and scaffold groups, recomputed
    mols = [Chem.MolFromSmiles(r["smiles"]) for r in records]
    d = rep["descriptors"]
    if d["ids"] != ids:
        bad.append("descriptor IDs")
    tpsa = [round(rdMolDescriptors.CalcTPSA(m), 1) for m in mols]
    hbd = [rdMolDescriptors.CalcNumHBD(m) for m in mols]
    hba = [rdMolDescriptors.CalcNumHBA(m) for m in mols]
    scaf = []
    for m in mols:
        core = MurckoScaffold.GetScaffoldForMol(m)
        scaf.append(Chem.MolToSmiles(core, isomericSmiles=False) if core.GetNumAtoms() else "")
    for name, want in (("tpsa", tpsa), ("hbd", hbd), ("hba", hba)):
        diff = [ids[i] for i in range(len(ids)) if abs(d[name][i] - want[i]) > 1e-9]
        print(f"{name}: {len(ids) - len(diff)} of {len(ids)} values agree")
        bad += [f"{name} {x}" for x in diff]
    page_groups, rdkit_groups = {}, {}
    for i in range(len(ids)):
        if (d["scaffold"][i] < 0) != (scaf[i] == ""):
            bad.append(f"scaffold presence {ids[i]}")
        if scaf[i]:
            page_groups.setdefault(d["scaffold"][i], set()).add(i)
            rdkit_groups.setdefault(scaf[i], set()).add(i)
    same_partition = sorted(map(sorted, page_groups.values())) == sorted(map(sorted, rdkit_groups.values()))
    print(f"scaffolds: {len(rdkit_groups)} distinct, {scaf.count('')} acyclic molecules without one; "
          f"same grouping as the page: {same_partition}")
    if not same_partition:
        bad.append("scaffold grouping")
    for f in rep.get("filtered", []):
        q = ids.index(f["q"])
        p = {k: v[0] for k, v in parse_qs(f["hash"].lstrip("&")).items()}
        def keep(j):
            return ((p.get("scaf") != "1" or not scaf[q] or scaf[j] == scaf[q])
                    and ("tpsa" not in p or tpsa[j] <= float(p["tpsa"]))
                    and ("hbd" not in p or hbd[j] <= float(p["hbd"])) and ("hba" not in p or hba[j] <= float(p["hba"])))
        sims = DataStructs.BulkTanimotoSimilarity(fps[q], fps)
        want = sorted((j for j in range(len(ids)) if j != q and keep(j)), key=lambda j: (-sims[j], ids[j]))[:K]
        same = f["ids"] == [ids[j] for j in want] and all(abs(a - sims[j]) <= 1e-12 for a, j in zip(f["scores"], want))
        print(f"filtered search {f['q']} {f['hash']}: {len(want)} results, {'identical' if same else 'DIFFERENT'}")
        if not same:
            bad.append(f"filtered {f['q']} {f['hash']}")
    ok = not bad and worst <= 1e-12 and len(rep["all"]["results"]) == len(ids)
    print("all oracle checks passed" if ok else f"FAILED: {bad[:10]} (and {max(0, len(bad) - 10)} more)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1] if len(sys.argv) > 1 else ".")))
