"""Tests of the news20 benchmark helpers (needs sparse_som and scikit-learn).

Run: python -m pytest python/examples/test_news20_neighborhood_benchmark.py

The platform cases of peak_rss_mib are simulated: on a given machine, only the
native case of that machine really runs.
"""

import os
import sys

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
    assert os.path.isdir(info["module_path"])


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
