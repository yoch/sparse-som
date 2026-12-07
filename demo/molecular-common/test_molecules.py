"""The shared catalogue reproduces the historical profile of the molecular atlas."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

import molecules as mol

HERE = Path(__file__).resolve().parent
COMPARISON = HERE.parent / "molecular-atlas" / "comparison.json"


@pytest.fixture(scope="module")
def catalogue():
    return mol.load_and_standardize(mol.TSV_PATH)


def test_historical_profile_is_unchanged(catalogue):
    records, stats = catalogue
    data = json.loads(COMPARISON.read_text())["data"]
    assert mol.sha256_file(mol.TSV_PATH) == data["tsv_sha256"]
    assert stats["kept_unique"] == data["n_reference"] + data["n_queries"] == 3073
    ref, qry, _ = mol.historical_split(len(records))
    assert (len(ref), len(qry)) == (data["n_reference"], data["n_queries"])
    assert mol.sha256_text("\n".join(records[int(i)]["chembl_id"] for i in ref)) == data["reference_ids_sha256"]
    assert mol.sha256_text("\n".join(records[int(i)]["chembl_id"] for i in qry)) == data["query_ids_sha256"]
    assert mol.fingerprints_sha256(records, ref, qry) == data["fingerprints_sha256"]


def test_merged_duplicates_are_traced(catalogue):
    records, stats = catalogue
    merged = [i for r in records for i in r["merged_ids"]]
    assert len(merged) == stats["duplicates_removed"]
    kept = {r["chembl_id"] for r in records}
    assert not kept & set(merged) and len(set(merged)) == len(merged)
    # the kept ID is the first in ChEMBL ID order
    assert all(r["chembl_id"] < m for r in records for m in r["merged_ids"])


def test_chirality_is_not_encoded():
    gen = mol.fingerprint_generator()
    from rdkit import Chem
    l_ala, d_ala = (gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in ("C[C@@H](N)C(=O)O", "C[C@H](N)C(=O)O"))
    assert list(l_ala.GetOnBits()) == list(d_ala.GetOnBits())


def test_needs_neither_sparse_som_nor_umap():
    code = ("import sys\n"
            "class Block:\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name.split('.')[0] in ('sparse_som', 'umap', 'pynndescent', 'numba', 'sklearn', 'scipy'):\n"
            "            raise ImportError('blocked: ' + name)\n"
            "sys.meta_path.insert(0, Block())\n"
            f"sys.path.insert(0, {str(HERE)!r})\n"
            "import molecules\n"
            "records, stats = molecules.load_and_standardize()\n"
            "print(len(records))\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "3073"
