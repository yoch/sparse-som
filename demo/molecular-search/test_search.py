"""Tests of the exact search demo: its catalogue export, its build without the
atlas machinery, and (through Node) the search engine of the page."""

import base64
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "molecular-common"))
import build_search  # noqa: E402
import molecules as mol  # noqa: E402

COMPARISON = HERE.parent / "molecular-atlas" / "comparison.json"
BLOCKED = ("sparse_som", "umap", "pynndescent", "numba", "sklearn", "scipy")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """The demo built in a process that cannot import the atlas machinery."""
    out = tmp_path_factory.mktemp("search")
    code = ("import sys\n"
            "class Block:\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            f"        if name.split('.')[0] in {BLOCKED!r}:\n"
            "            raise ImportError('blocked: ' + name)\n"
            "sys.meta_path.insert(0, Block())\n"
            f"sys.path.insert(0, {str(HERE)!r})\n"
            "import build_search\n"
            f"sys.exit(build_search.main(['--out', {str(out)!r}]))\n")
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr
    return out


def load(out: Path) -> dict:
    text = (out / "catalogue.js").read_text(encoding="utf-8")
    prefix = "window.SEARCH_CATALOGUE = "
    assert text.startswith(prefix) and text.endswith(";\n")
    return json.loads(text[len(prefix):-2].replace("<\\/", "</"))


def test_build_needs_no_atlas_machinery_and_writes_every_file(built):
    for name in ("index.html", "search_core.js", "catalogue.js", "build_info.json"):
        assert (built / name).is_file()
    data = load(built)
    assert len(list((built / "mol").glob("*.svg"))) == len(data["ids"]) == 3073


def test_catalogue_is_the_historical_profile(built):
    data, recorded = load(built), json.loads(COMPARISON.read_text())["data"]
    split = data["meta"]["historical_split"]
    assert split["reference_ids_sha256"] == recorded["reference_ids_sha256"]
    assert split["query_ids_sha256"] == recorded["query_ids_sha256"]
    assert split["fingerprints_sha256"] == recorded["fingerprints_sha256"]
    assert data["meta"]["source"]["tsv_sha256"] == recorded["tsv_sha256"]
    assert all(data["on_atlas"])


def test_exported_bits_are_the_rdkit_fingerprints(built):
    data = load(built)
    flat = np.frombuffer(base64.b64decode(data["fp"]), dtype="<u2")
    assert len(flat) == sum(data["n_bits"])
    records, _ = mol.load_and_standardize()
    start = 0
    for r, n, cid in zip(records, data["n_bits"], data["ids"]):
        assert cid == r["chembl_id"] and flat[start:start + n].tolist() == r["on_bits"]
        start += n
    merged = [m[0] for pairs in data["merged"].values() for m in pairs]
    assert len(merged) == len(set(merged)) and not set(merged) & set(data["ids"])
    assert data["merged"]["CHEMBL1642"] == [["CHEMBL941", "IMATINIB"]]


def test_encode_refuses_bits_out_of_order_or_range():
    with pytest.raises(ValueError):
        build_search.encode_on_bits([{"chembl_id": "X", "on_bits": [3, 1]}])
    with pytest.raises(ValueError):
        build_search.encode_on_bits([{"chembl_id": "X", "on_bits": [1, mol.FP_BITS]}])


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_search_engine_in_node():
    run = subprocess.run(["node", "--test", str(HERE / "test_search_core.js")], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr
