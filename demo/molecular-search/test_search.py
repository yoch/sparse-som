"""Tests of the exact search demo: its catalogue export, its build without the
atlas machinery, and (through Node) the search engine of the page."""

import base64
import csv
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
    for name in ("index.html", "search_core.js", "lazy_load.js", "catalogue.js", "smiles.js", "build_info.json"):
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


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_lazy_loading_in_node():
    run = subprocess.run(["node", "--test", str(HERE / "test_lazy_load.js")], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr


@pytest.fixture(scope="module")
def exploratory(tmp_path_factory):
    out = tmp_path_factory.mktemp("exploratory")
    assert build_search.main(["--profile", "exploratory-v1", "--out", str(out)]) == 0
    return out


def test_exploratory_profile_extends_the_historical_one_unchanged(built, exploratory):
    hist, data = load(built), load(exploratory)
    n = len(hist["ids"])
    assert data["meta"]["profile"] == "exploratory-v1"
    assert data["ids"][:n] == hist["ids"] and data["n_bits"][:n] == hist["n_bits"]
    assert data["meta"]["historical_split"] == hist["meta"]["historical_split"]
    flat_h = base64.b64decode(hist["fp"])
    assert base64.b64decode(data["fp"])[:len(flat_h)] == flat_h
    assert data["on_atlas"] == [1] * n + [0] * (len(data["ids"]) - n)
    for key in ("tpsa", "hbd", "hba", "scaffold", "series", "names"):
        assert len(data[key]) == len(data["ids"])
    # only the added molecules are drawn; the historical drawings are shared
    assert {p.stem for p in (exploratory / "mol").glob("*.svg")} == set(data["ids"][n:])


def test_exploratory_profile_accounts_for_every_fetched_molecule_and_activity(exploratory):
    data = load(exploratory)
    text = (exploratory / "activities.js").read_text(encoding="utf-8")
    acts = json.loads(text[len("window.SEARCH_ACTIVITIES = "):-2].replace("<\\/", "</"))
    pos = {cid: i for i, cid in enumerate(data["ids"])}
    alias = {m[0]: kept for kept, pairs in data["merged"].items() for m in pairs}
    with open(build_search.EXPERIMENTS / "exploratory_v1_series.tsv", encoding="utf-8") as f:
        fetched = list(csv.DictReader(f, delimiter="\t"))
    for r in fetched:
        kept = r["chembl_id"] if r["chembl_id"] in pos else alias[r["chembl_id"]]
        assert r["series"] in data["series"][pos[kept]]
    with open(build_search.EXPERIMENTS / "exploratory_v1_activities.tsv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert sum(len(v) for v in acts.values()) == len(rows)
    assert all(data["series"][pos[k]] for k in acts)
    info = json.loads((exploratory / "build_info.json").read_text())["exploratory"]
    assert info["dropped"] == 0 and info["added"] == len(data["ids"]) - 3073


def test_exploratory_aliases_are_clean_and_resolve(built, exploratory):
    """No entry lists itself or an alias twice; every fetched ID resolves to one kept entry."""
    hist, data = load(built), load(exploratory)
    ids = set(data["ids"])
    for kept, pairs in data["merged"].items():
        alias_ids = [m[0] for m in pairs]
        assert kept not in alias_ids, f"{kept} lists itself as an alias"
        assert len(alias_ids) == len(set(alias_ids)), f"{kept} lists an alias twice"
        assert not set(alias_ids) & ids, f"{kept} lists a catalogue ID as an alias"
    every_alias = [m[0] for pairs in data["merged"].values() for m in pairs]
    assert len(every_alias) == len(set(every_alias)), "an alias is listed under two entries"
    # the historical aliases are unchanged; examples from the review
    for kept, pairs in hist["merged"].items():
        assert data["merged"][kept][:len(pairs)] == pairs
    assert data["merged"]["CHEMBL1642"] == [["CHEMBL941", "IMATINIB"]]
    assert data["merged"]["CHEMBL1144"] == [["CHEMBL690", "PRAVASTATIN SODIUM"]]
    # every fetched ID resolves to a kept entry, which carries its series
    resolve = {i: i for i in data["ids"]} | {m[0]: kept for kept, pairs in data["merged"].items() for m in pairs}
    pos = {cid: i for i, cid in enumerate(data["ids"])}
    with open(build_search.EXPERIMENTS / "exploratory_v1_series.tsv", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            assert r["series"] in data["series"][pos[resolve[r["chembl_id"]]]]
    # the counts of the catalogue are unchanged: 785 fetched = 767 added + 17 historical + 1 duplicate among the new
    info = json.loads((exploratory / "build_info.json").read_text())["exploratory"]
    assert info["fetched_molecules"] == 785 and info["added"] == 767 and info["merged_into_historical"] == 17
    assert info["standardization"]["duplicates_removed"] == 18
    assert info["aliases_added"] == len(every_alias) - sum(len(p) for p in hist["merged"].values())
