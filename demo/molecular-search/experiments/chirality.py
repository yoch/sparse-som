"""Chirality experiment (protocol: CHIRALITY.md, committed before this script ran).

    python3 demo/molecular-search/experiments/chirality.py

Writes chirality_results.json next to this script and prints a summary.
"""

import json
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, __version__ as RDKIT_VERSION
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "molecular-common"))
import molecules as mol  # noqa: E402

K = 10
CORES = {
    "steroid": "[#6]1~[#6]~[#6]~[#6]2~[#6](~[#6]~1)~[#6]~[#6]~[#6]1~[#6]~2~[#6]~[#6]~[#6]2~[#6]~[#6]~[#6]~[#6]~1~2",
    "penam": "O=C1CC2SCCN12",
    "cephem": "O=C1CC2SCC=CN12",
    "1,4-benzodiazepine": "[#6]1~[#6]~[#6]~[#6]2~[#6](~[#6]~1)~[#6]~[#7]~[#6]~[#6]~[#7]~2",
    "4-quinolone-3-carboxylic acid": "O=C([OX2H1,OX1-])c1c[#7]c2ccccc2c1=O",
}


def top_k(sims_row, q, ids):
    order = sorted((j for j in range(len(ids)) if j != q), key=lambda j: (-sims_row[j], ids[j]))
    return order[:K]


def has_stereo(m) -> bool:
    if any(a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in m.GetAtoms()):
        return True
    return any(b.GetStereo() != Chem.BondStereo.STEREONONE for b in m.GetBonds())


def main() -> int:
    records, _ = mol.load_and_standardize()
    ids = [r["chembl_id"] for r in records]
    mols = [Chem.MolFromSmiles(r["smiles"]) for r in records]
    gens = {"A": rdFingerprintGenerator.GetMorganGenerator(radius=mol.FP_RADIUS, fpSize=mol.FP_BITS, includeChirality=False),
            "B": rdFingerprintGenerator.GetMorganGenerator(radius=mol.FP_RADIUS, fpSize=mol.FP_BITS, includeChirality=True)}
    fps = {k: [g.GetFingerprint(m) for m in mols] for k, g in gens.items()}
    # A reproduces the catalogue's fingerprints
    assert all(list(f.GetOnBits()) == r["on_bits"] for f, r in zip(fps["A"], records))
    n = len(ids)
    S = {k: np.array([DataStructs.BulkTanimotoSimilarity(f, fps[k]) for f in fps[k]]) for k in fps}
    top = {k: [top_k(S[k][q], q, ids) for q in range(n)] for k in S}

    stereo = np.array([has_stereo(m) for m in mols])
    flat_smiles = []
    for m in mols:
        c = Chem.Mol(m)
        Chem.RemoveStereochemistry(c)
        flat_smiles.append(Chem.MolToSmiles(c))
    groups = {}
    for i, s in enumerate(flat_smiles):
        groups.setdefault(s, []).append(i)
    groups = [g for g in groups.values() if len(g) > 1]

    scaffold = [r["scaffold"] for r in records]
    patt = {name: Chem.MolFromSmarts(s) for name, s in CORES.items()}
    assert all(p is not None for p in patt.values())
    has_core = {name: np.array([m.HasSubstructMatch(p) for m in mols]) for name, p in patt.items()}

    out = {"rdkit": RDKIT_VERSION, "k": K, "molecules": n,
           "fingerprint_A": f"Morgan r{mol.FP_RADIUS} {mol.FP_BITS} bits, includeChirality=False",
           "fingerprint_B": f"Morgan r{mol.FP_RADIUS} {mol.FP_BITS} bits, includeChirality=True"}

    # controls
    free = np.flatnonzero(~stereo)
    bits_same = sum(list(fps["A"][i].GetOnBits()) == list(fps["B"][i].GetOnBits()) for i in free)
    sub = np.ix_(free, free)
    out["controls"] = {"molecules_without_stereo": int(len(free)), "with_identical_bits": int(bits_same),
                       "pairs_between_them": int(len(free) * (len(free) - 1) // 2),
                       "pairs_with_a_different_score": int(np.count_nonzero(np.triu(S["A"][sub] != S["B"][sub], 1)))}
    out["molecules_with_stereo"] = int(stereo.sum())

    # scores
    iu = np.triu_indices(n, 1)
    d = S["B"][iu] - S["A"][iu]
    out["pair_scores"] = {"pairs": int(len(d)), "changed": int(np.count_nonzero(d)), "increased": int(np.count_nonzero(d > 0)),
                          "decreased": int(np.count_nonzero(d < 0)), "min_change": float(d.min()), "max_change": float(d.max()),
                          "identical_fingerprints_A": int(np.count_nonzero(S["A"][iu] == 1.0)),
                          "identical_fingerprints_B": int(np.count_nonzero(S["B"][iu] == 1.0))}

    # results that change
    replaced = np.array([K - len(set(top["A"][q]) & set(top["B"][q])) for q in range(n)])
    reordered = sum(top["A"][q] != top["B"][q] for q in range(n))
    out["results"] = {"queries": n, "same_list": int(n - reordered), "same_set_other_order": int(reordered - np.count_nonzero(replaced)),
                      "with_replaced_results": int(np.count_nonzero(replaced)),
                      "replaced_histogram": {int(v): int(c) for v, c in zip(*np.unique(replaced, return_counts=True))},
                      "with_replaced_results_among_stereo_free_queries": int(np.count_nonzero(replaced[free]))}
    ex = sorted(range(n), key=lambda q: (-replaced[q], ids[q]))[:5]
    out["examples"] = [{"query": ids[q], "name": records[q]["name"], "replaced": int(replaced[q]),
                        "A": [[ids[j], round(float(S["A"][q][j]), 4)] for j in top["A"][q]],
                        "B": [[ids[j], round(float(S["B"][q][j]), 4)] for j in top["B"][q]]} for q in ex]

    # stereoisomer groups
    st = []
    for g in groups:
        for q in g:
            others = [j for j in g if j != q]
            first = {k: set(top[k][q][:len(others)]) == set(others) for k in top}
            st.append({"query": ids[q], "group": [ids[j] for j in g],
                       "score_A": [round(float(S["A"][q][j]), 4) for j in others],
                       "score_B": [round(float(S["B"][q][j]), 4) for j in others],
                       "others_rank_first_A": first["A"], "others_rank_first_B": first["B"]})
    out["stereoisomer_groups"] = {
        "groups": len(groups), "molecules": int(sum(len(g) for g in groups)),
        "queries_with_identical_fingerprint_A": sum(any(s == 1.0 for s in x["score_A"]) for x in st),
        "queries_with_identical_fingerprint_B": sum(any(s == 1.0 for s in x["score_B"]) for x in st),
        "others_rank_first_A": sum(x["others_rank_first_A"] for x in st),
        "others_rank_first_B": sum(x["others_rank_first_B"] for x in st),
        "queries": st}

    # cores and scaffolds (independent of either fingerprint)
    cores = {}
    for name in CORES:
        qs = np.flatnonzero(has_core[name])
        share = {k: [float(np.mean(has_core[name][top[k][q]])) for q in qs] for k in top}
        worse = [ids[q] for q, a, b in zip(qs, share["A"], share["B"]) if b < a]
        better = [ids[q] for q, a, b in zip(qs, share["A"], share["B"]) if b > a]
        cores[name] = {"queries": int(len(qs)), "mean_share_A": float(np.mean(share["A"])) if len(qs) else None,
                       "mean_share_B": float(np.mean(share["B"])) if len(qs) else None,
                       "queries_lower_B": worse, "queries_higher_B": better}
    out["cores"] = cores
    sc = [q for q in range(n) if scaffold[q]]
    same = {k: [float(np.mean([scaffold[j] == scaffold[q] for j in top[k][q]])) for q in sc] for k in top}
    out["murcko_scaffold"] = {"queries_with_a_scaffold": len(sc), "mean_share_same_scaffold_A": float(np.mean(same["A"])),
                              "mean_share_same_scaffold_B": float(np.mean(same["B"])),
                              "queries_lower_B": int(sum(b < a for a, b in zip(same["A"], same["B"]))),
                              "queries_higher_B": int(sum(b > a for a, b in zip(same["A"], same["B"])))}

    (HERE / "chirality_results.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    summary = {k: v for k, v in out.items() if k not in ("examples", "stereoisomer_groups")}
    summary["stereoisomer_groups"] = {k: v for k, v in out["stereoisomer_groups"].items() if k != "queries"}
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
