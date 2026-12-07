"""Tests of the news20 benchmark helpers (needs sparse_som and scikit-learn).

Run: python -m pytest python/examples/test_news20_neighborhood_benchmark.py

The platform cases of peak_rss_mib are simulated: on a given machine, only the
native case of that machine really runs.
"""

import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import news20_neighborhood_benchmark as bench


def test_peak_rss_linux_is_in_kib():
    assert bench.peak_rss_mib("linux", lambda: 3 * 1024) == 3.0


def test_peak_rss_macos_is_in_bytes():
    assert bench.peak_rss_mib("darwin", lambda: 3 * 1024 * 1024) == 3.0


@pytest.mark.parametrize("name", ["win32", "cygwin", "freebsd14", "emscripten"])
def test_peak_rss_unsupported_platform(name):
    assert bench.peak_rss_mib(name, lambda: 1024) is None


def test_peak_rss_getrusage_error():
    def fail():
        raise OSError("no rusage")
    assert bench.peak_rss_mib("linux", fail) is None


def test_peak_rss_without_resource_module(monkeypatch):
    monkeypatch.setitem(sys.modules, "resource", None)  # import resource -> ImportError
    assert bench.peak_rss_mib("linux") is None


def test_peak_rss_native():
    peak = bench.peak_rss_mib()
    if not (sys.platform.startswith("linux") or sys.platform == "darwin"):
        assert peak is None
        return
    # a wrong unit is off by a factor 1024: beyond the machine's memory
    phys_mib = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**20
    big = np.ones(64 * 2**20 // 8)  # 64 MiB, touched
    peak = bench.peak_rss_mib()
    assert 64 <= peak <= phys_mib
    del big


def test_engine_is_recent_enough():
    bench.check_engine()
    info = bench.engine_provenance()
    assert info["version"] == bench.sparse_som.__version__
    assert os.path.isfile(info["package_file"]) and os.path.isfile(info["extension_file"])
    assert info["commit_status"]          # always says how the commit was (not) established


############################ engine provenance ############################
#
# Each case builds directories holding a copy of the installed sparse_som
# package (with its native extension), with or without pip-like metadata,
# and calls engine_provenance() in a fresh interpreter whose PYTHONPATH
# puts them first, so that the real import machinery picks the engine.

ENGINE_DIR = Path(bench.sparse_som.__file__).resolve().parent
FAKE_COMMIT = "0123456789abcdef0123456789abcdef01234567"
VCS_URL = {"url": "https://github.com/yoch/sparse-som", "subdirectory": "python",
           "vcs_info": {"vcs": "git", "commit_id": FAKE_COMMIT}}


def _record_line(root, f):
    digest = hashlib.sha256(f.read_bytes()).digest()
    b64 = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
    return "%s,sha256=%s,%d" % (f.relative_to(root).as_posix(), b64, f.stat().st_size)


def _engine_copy(root, direct_url=None, metadata=True):
    """root/sparse_som: a copy of the engine; root/sparse_som-*.dist-info if metadata."""
    root.mkdir()
    shutil.copytree(ENGINE_DIR, root / "sparse_som", ignore=shutil.ignore_patterns("__pycache__"))
    if not metadata:
        return root
    info = root / ("sparse_som-%s.dist-info" % bench.sparse_som.__version__)
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: sparse_som\nVersion: %s\n"
                                   % bench.sparse_som.__version__)
    if direct_url is not None:
        (info / "direct_url.json").write_text(json.dumps(direct_url))
    lines = [_record_line(root, f) for f in sorted(root.rglob("*")) if f.is_file()]
    lines.append("%s/RECORD,," % info.name)
    (info / "RECORD").write_text("\n".join(lines) + "\n")
    return root


def _provenance(tmp_path, *dirs):
    code = ("import json, sys; sys.path.insert(0, %r); import news20_neighborhood_benchmark as b; "
            "print(json.dumps(b.engine_provenance()))" % str(Path(bench.__file__).resolve().parent))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(d) for d in dirs] + [p for p in [env.get("PYTHONPATH")] if p])
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env,
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    info = json.loads(out.stdout.strip().splitlines()[-1])
    assert Path(info["extension_file"]).is_relative_to(Path(dirs[0]).resolve()), info  # imported from dirs[0]
    return info


def test_provenance_vcs_install_keeps_its_commit(tmp_path):
    a = _engine_copy(tmp_path / "A", VCS_URL)
    info = _provenance(tmp_path, a)
    assert info["commit"] == FAKE_COMMIT
    assert info["install_url"] == VCS_URL["url"]
    assert info["distribution"] == str(a.resolve())


def test_provenance_copy_does_not_inherit_a_masked_vcs_commit(tmp_path):
    # B, a copy without metadata, is imported; A's VCS record describes other files
    a = _engine_copy(tmp_path / "A", VCS_URL)
    b = _engine_copy(tmp_path / "B", metadata=False)
    info = _provenance(tmp_path, b, a)
    assert info["commit"] is None and info["install_url"] is None and info["distribution"] is None
    assert info["commit_status"].startswith("unknown: no installed sparse_som distribution lists")


def test_provenance_modified_files_lose_the_commit(tmp_path):
    a = _engine_copy(tmp_path / "A", VCS_URL)
    with open(a / "sparse_som" / "__init__.py", "a") as f:
        f.write("\n# rebuilt in place\n")
    info = _provenance(tmp_path, a)
    assert info["commit"] is None and info["install_url"] is None
    assert "differ" in info["commit_status"]


def test_provenance_local_install_has_no_commit(tmp_path):
    local = {"url": "file:///somewhere/sparse-som/python", "dir_info": {}}
    a = _engine_copy(tmp_path / "A", local)
    info = _provenance(tmp_path, a)
    assert info["commit"] is None
    assert info["install_url"] == local["url"]
    assert "local or archive install" in info["commit_status"]


def test_provenance_without_direct_url(tmp_path):
    a = _engine_copy(tmp_path / "A")
    info = _provenance(tmp_path, a)
    assert info["commit"] is None and info["install_url"] is None
    assert "no direct_url.json" in info["commit_status"]


def test_provenance_without_metadata(tmp_path):
    b = _engine_copy(tmp_path / "B", metadata=False)
    info = _provenance(tmp_path, b)
    assert info["commit"] is None and info["distribution"] is None
    assert info["commit_status"].startswith("unknown:")


def test_edge_neighbors():
    planar = bench.edge_neighbors_rect(3, 4, toroidal=False)
    assert sorted(len(n) for n in planar) == [2] * 4 + [3] * 6 + [4] * 2
    assert sorted(planar[0]) == [1, 4]
    torus = bench.edge_neighbors_rect(3, 4, toroidal=True)
    assert all(len(n) == 4 for n in torus)
    assert sorted(torus[0]) == [1, 3, 4, 8]


def test_neighbor_votes_tie_break():
    # 3 classes; cells 0 and 1 vote class 0, cells 2 and 3 class 2
    counts = np.array([[5, 0, 0], [3, 2, 0], [0, 0, 9], [1, 0, 2]])
    maj = counts.argmax(axis=1)
    doc, doc_tied, cell, cell_tied = bench.neighbor_votes([0, 1, 2, 3], counts, maj, 3)
    assert (doc, doc_tied) == (2, False)      # 9 + 2 documents of class 2
    assert (cell, cell_tied) == (2, True)     # 2 cells each: the documents decide
    doc, _, cell, cell_tied = bench.neighbor_votes([0, 1], counts, maj, 3)
    assert (doc, cell, cell_tied) == (0, 0, False)
    empty = np.zeros((2, 3), dtype=int)
    assert bench.neighbor_votes([0, 1], empty, np.array([-1, -1]), 3) == (-1, False, -1, False)


def test_bracket():
    by_m = {m: {"mean_cands": 100.0 * m} for m in bench.KM_MS}
    assert bench.bracket(by_m, 250.0) == (2, 3)
    assert bench.bracket(by_m, 300.0) == (3, 3)
    assert bench.bracket(by_m, 50.0) == (None, 1)
    assert bench.bracket(by_m, 900.0) == (6, None)
