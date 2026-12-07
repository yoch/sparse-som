"""The molecule catalogue shared by the molecular demos.

Loading and standardizing the committed ChEMBL extract, the ChEMBL IDs and
their metadata, the Morgan fingerprints, the historical reference/query split
and the structure drawings. It needs RDKit and numpy only: no SOM, UMAP or
sparse-som, so that a demo can build its catalogue without training anything.

The historical profile (the molecules, their IDs, their fingerprints and the
80/20 split of the molecular atlas) must not change: test_molecules.py checks
it against the hashes recorded by the atlas build (comparison.json).
"""

import csv
import hashlib
import re
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger, __version__ as RDKIT_VERSION
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
TSV_PATH = HERE.parent / "molecular-atlas" / "chembl37_phase3_small_molecules.tsv"
CHEMBL_VERSION = "ChEMBL_37"
CHEMBL_RELEASE_DATE = "2026-05-01"
CHEMBL_LICENSE = "CC BY-SA 3.0"
CHEMBL_ATTRIBUTION = ("ChEMBL data is from http://www.ebi.ac.uk/chembl - the version of ChEMBL is chembl_37")

FP_RADIUS = 2
FP_BITS = 2048
FP_CHIRALITY = False      # RDKit's default: stereoisomers can share a fingerprint
SPLIT_SEED = 42
TRAIN_FRAC = 0.80

__all__ = [
    "RDKIT_VERSION", "TSV_PATH", "FP_RADIUS", "FP_BITS", "FP_CHIRALITY", "SPLIT_SEED", "TRAIN_FRAC",
    "sha256_file", "sha256_text", "fingerprint_generator", "load_and_standardize", "standardize_rows", "historical_split",
    "fingerprints_sha256", "render_mol_svg",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def fingerprint_generator():
    return rdFingerprintGenerator.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_BITS,
                                                     includeChirality=FP_CHIRALITY)


def load_and_standardize(tsv_path: Path = TSV_PATH):
    """Standardize SMILES with RDKit, filter size, deduplicate by canonical SMILES.

    Records keep the order of the TSV (sorted by ChEMBL ID); a duplicate keeps
    the first ChEMBL ID and is listed, with its name, in the ``merged_ids`` and
    ``merged_names`` of that record.
    """
    with open(tsv_path, "r", encoding="utf-8") as f:
        return standardize_rows(csv.DictReader(f, delimiter="\t"))


def standardize_rows(rows, seen_smiles=None):
    """The records of ``rows`` (dicts with chembl_id, pref_name, max_phase and
    raw_smiles), standardized, filtered and deduplicated. ``seen_smiles`` maps
    the standardized SMILES already in a catalogue to their record: a row with
    one of these structures is merged into that record instead of added.
    The mapping is updated with the new records.

    ``duplicates_removed`` counts the rows whose structure was already there.
    A row adds its ID to ``merged_ids`` (and its name to ``merged_names``) only
    if that ID is not the kept record's own ID and not already listed: a
    record never lists itself, and lists each alias once."""
    lfc = rdMolStandardize.LargestFragmentChooser()
    uncharger = rdMolStandardize.Uncharger()
    fgen = fingerprint_generator()

    raw_count = 0
    parse_fail = 0
    size_filtered = 0
    dup_removed = 0
    seen_smiles = {} if seen_smiles is None else seen_smiles
    records = []

    for row in rows:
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
            # a structure already in the catalogue: counted as a duplicate; its ID becomes an alias of the
            # kept record only if it is neither that record's own ID nor one of its aliases already
            dup_removed += 1
            kept = seen_smiles[std_smi]
            if cid != kept["chembl_id"] and cid not in kept["merged_ids"]:
                kept["merged_ids"].append(cid)
                kept["merged_names"].append(name or cid)
            continue

        fp = fgen.GetFingerprint(mol)
        on_bits = list(fp.GetOnBits())
        if not on_bits:
            size_filtered += 1
            continue

        logp = Descriptors.MolLogP(mol)
        # descriptors of the standardized structure; never part of the fingerprint
        tpsa = rdMolDescriptors.CalcTPSA(mol)          # Ertl topological polar surface area, N and O only, Å²
        hbd = rdMolDescriptors.CalcNumHBD(mol)         # RDKit's H-bond donor count
        hba = rdMolDescriptors.CalcNumHBA(mol)         # RDKit's H-bond acceptor count
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        rec = {
            "chembl_id": cid,
            "name": name or cid,
            "max_phase": phase,
            "smiles": std_smi,
            "source_smiles": raw_smi,
            "mw": round(float(mw), 1),
            "logp": round(float(logp), 2),
            "tpsa": round(float(tpsa), 1),
            "hbd": int(hbd),
            "hba": int(hba),
            "n_bits": len(on_bits),
            "on_bits": on_bits,
            "scaffold": scaf,
            "merged_ids": [],
            "merged_names": [],
        }
        seen_smiles[std_smi] = rec
        records.append(rec)

    stats = {
        "raw_count": raw_count,
        "parse_fail": parse_fail,
        "size_filtered": size_filtered,
        "duplicates_removed": dup_removed,
        "kept_unique": len(records),
    }
    return records, stats


def historical_split(n: int):
    """Reference and query indices of the molecular atlas: a permutation drawn
    with SPLIT_SEED, its first round(TRAIN_FRAC * n) entries being the references.
    Also returns the generator, in the state the atlas build continues from."""
    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(n)
    n_ref = int(round(n * TRAIN_FRAC))
    return perm[:n_ref], perm[n_ref:], rng


def fingerprints_sha256(records, *index_lists) -> str:
    """The atlas build's fingerprint hash: for each index list in turn, the CSR
    row pointers then column indices, as int64."""
    h = hashlib.sha256()
    for idx in index_lists:
        indptr, cols = [0], []
        for i in idx:
            cols.extend(records[int(i)]["on_bits"])
            indptr.append(len(cols))
        h.update(np.asarray(indptr, dtype=np.int64).tobytes())
        h.update(np.asarray(cols, dtype=np.int64).tobytes())
    return h.hexdigest()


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
