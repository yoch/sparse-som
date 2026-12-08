# `news20` neighborhood class-survival benchmark (#28)

[`news20_neighborhood_benchmark.py`](news20_neighborhood_benchmark.py) measures how much class information survives in the **neighboring cells** of a map when the winning cell is masked. It separates the browsing value of the 2D SOM topology from classification by the winning prototype.

## Dataset and preprocessing

- **Corpus:** [`datasets/news20.scale`](../../datasets/news20.scale): 15,935 documents, 62,061 features, 1,272,569 nonzeros, 20 classes, LIBSVM 1-based format. The rows are already L2-normalized.
- **Loading:** `sklearn.datasets.load_svmlight_file(..., zero_based=False, dtype=np.float32)`, then canonical `float32` CSR (sorted indices, duplicates summed).

## Protocol

- **Split:** stratified 80/20 split, 12,748 training and 3,187 test documents.
- **Paired initializations:** `K = H × W` distinct training documents, sampled without replacement, are the initial prototypes of all four methods:
  - `BSom` with a planar rectangular grid;
  - `BSom` with a toroidal rectangular grid;
  - `KMeans` (Lloyd);
  - `MiniBatchKMeans` (`batch_size=1024`).
- **Training:** 8 epochs for `BSom`, at most 8 iterations for the K-means methods. `BSom` uses the default linear radius schedule, from `r0 = min(H, W) / 2` (4 on the `8×8` map) at the first epoch to `rN = 0.5` at the last.
  - `max_iter=8` is only a cap. `KMeans` ran all 8 iterations in every run.
  - `MiniBatchKMeans` stopped before the cap, on its own criteria, in 8 of the nine 8×8 runs: 5, 4, 5, 4, 7, 5, 6, 8 and 5 iterations.
  - The results describe this configuration, not converged K-means.
- **Calibration:** training labels give each cell its per-class document counts.
- **Neighbors, with the winning cell masked:**
  - `BSom`: the edge-sharing grid cells, at most 4 on the planar grid and exactly 4 on the toroidal one;
  - K-means: the `m` nearest other centroids of the winning centroid, for `m = 1…6`. These centroids depend only on the winning centroid, not on the query. This is a static navigation graph, like the map grid: the benchmark does not compare the map with a search that picks clusters by their distance to each query.
- **Two votes:**
  - **document vote**, the main result: the training label counts are summed over the neighbor cells;
  - **cell vote:** each occupied neighbor cell votes once for its majority class.
    - With 4 neighbors this vote is tied for 44–90 % of the queries, depending on the map.
    - Ties are broken by the document counts of the tied classes, then by the lowest class index.
    - It is therefore a hybrid vote, often decided by the document counts. It is not an independent, fully unweighted check of the document vote.
- **Empty neighborhoods:** a query whose neighbors hold no training document counts as an error.
- **Shuffled control:** the same `BSom` cells are placed at random on the grid, averaged over 100 placements per run.
- **Candidate-matched comparison:** per run, `BSom` is compared with the two K-means neighborhoods whose mean candidate counts bracket its own: `m_lo`, the largest `m` with fewer candidates, and `m_hi`, the smallest `m` with more. Both comparisons use the same split and initialization. The tables give the number of runs `BSom` wins.
  - The budgets match on average over the queries, not query by query: the number of candidates varies with the winning cell or cluster in both methods.
  - Beating both bounds also means beating any random mix of `m_lo` and `m_hi` tuned to the same expected mean budget. The accuracy of such a mix lies between the two.

Values are given as the median over runs, with the range in brackets. The winning-cell column gives each method's accuracy once, in its first row.

**Replications.** The nine 8×8 runs are 3 stratified splits of the same corpus × 3 initializations. Their training and test sets overlap, so they are not independent experiments. A count such as "9/9" describes these runs; it is not a significance test.

## Environment

- Linux x86_64 with 4 CPUs, `OMP_NUM_THREADS=2` and `OPENBLAS_NUM_THREADS=2`.
- Python 3.13.18, `numpy` 2.5.5, `scipy` 1.18.1, `scikit-learn` 1.9.1.
- `sparse_som` engine: pip install from git at commit `054ce4f` (master, the base of this benchmark).
  - Its `__version__` is 0.6.2, but it is **not** the 0.6.2 release (see [Run](#run)).
  - The JSON ties this commit to the imported package and extension files.
- Script: commit `040f6d1`, clean checkout.
- Full benchmark: 97.3 s.
- Peak RSS of **the whole Python process** (dataset, scikit-learn models and every run): 461 MiB.
  - Measured on Linux (`ru_maxrss` in KiB). The script converts the macOS value, which is in bytes.
  - Elsewhere, Windows included, the value is reported as unavailable.

[`news20_neighborhood_benchmark.json`](news20_neighborhood_benchmark.json) holds every per-run value of this run, with its parameters, thread settings and provenance. The earlier reference run, by script `f1f899a` with the same engine, gave the same accuracies, candidate counts and iteration counts. Timings and peak RSS vary between machines and runs; the accuracies and candidate counts do not change between runs on this machine.

Across platforms, the CI quick run (8×8, split 42, 5 permutations) gives identical `BSom` results on Linux, macOS and Windows. The scikit-learn K-means results differ slightly on macOS: 13.49 % instead of 13.43 % for the 4 nearest centroids, document vote. Small differences in the K-means rows on another platform are therefore expected.

## Results

### `8×8`, 9 runs (splits 42 / 43 / 44 × initialization seeds 11 / 22 / 33)

| Method | Winning cell % | Neighbors, document vote % | Neighbors, cell vote % | Mean candidates |
| --- | ---: | ---: | ---: | ---: |
| `BSom` planar (≤ 4 grid neighbors) | 36.90 [36.05–39.25] | **19.36** [16.03–29.87] | 18.23 [16.82–27.46] | 682 |
| shuffled planar grid | — | 3.91 [3.80–4.14] | 3.96 [3.81–4.21] | 694 |
| `BSom` toroidal (4 grid neighbors) | 35.99 [35.36–42.23] | **19.33** [13.65–22.15] | 20.14 [13.62–21.37] | 814 |
| shuffled toroidal grid | — | 3.94 [3.74–4.31] | 3.95 [3.79–4.29] | 793 |
| `KMeans`, nearest other centroid (`m=1`) | 37.65 [35.61–41.01] | 14.37 [10.39–16.88] | 14.37 [10.39–16.88] | 477 |
| `KMeans`, 2 nearest centroids | — | 14.62 [8.91–18.01] | 14.90 [9.54–18.29] | 888 |
| `KMeans`, 4 nearest centroids | — | 13.43 [9.51–16.69] | 11.33 [7.94–17.04] | 1609 |
| `MiniBatchKMeans`, nearest other centroid | 26.98 [22.40–31.66] | 6.87 [4.83–10.45] | 6.87 [4.83–10.45] | 1563 |
| `MiniBatchKMeans`, 4 nearest centroids | — | 4.52 [3.55–6.02] | 5.05 [4.05–6.31] | 5147 |

Cell-vote ties: 73 % [61–88] of the queries for the planar map, 63 % [57–73] for the toroidal one.

Paired comparison with `KMeans` on the 9 runs (runs that `BSom` wins):

| `BSom` grid | vs `m_lo` (mean candidates) | vs `m_hi` (mean candidates) |
| --- | --- | --- |
| planar (682) | `m=1` (477): document vote **9/9**, cell vote **9/9** | `m=2` (888): document vote **9/9**, cell vote **9/9** |
| toroidal (814) | `m=1` or `2` (514): document vote 7/9, cell vote 8/9 | `m=2` or `3` (926): document vote 8/9, cell vote 8/9 |

### Map size (split 42, seeds 11 / 22 / 33)

Document vote, median [range] over 3 runs, with the mean candidate count in parentheses. The 8×8 row is the 3 runs of split 42.

| Grid | `BSom` planar | `BSom` toroidal | Shuffled planar | `KMeans` `m_lo` | `KMeans` `m_hi` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `6×6` | 10.13 [5.65–14.56] (1156) | 8.10 [6.68–8.32] (1414) | 3.55 (1170) | `m=1`: 8.41 (748) | `m=2`: **10.29** (1333) |
| `8×8` | 19.36 [18.17–29.87] (707) | 20.08 [14.94–20.96] (834) | 3.91 (694) | `m=1`: 15.47 (455) | `m=2`: 14.84 (861) |
| `12×12` | **30.94** [25.38–32.04] (338) | 29.49 [25.16–31.13] (362) | 4.36 (323) | `m=1`: 19.92 (311) | `m=2`: 21.05 (613) |

Paired wins of the planar `BSom` against `KMeans`, document vote:
- `6×6`: 2/3 against `m=1` and 1/3 against `m=2`;
- `8×8`: 3/3 against both;
- `12×12`: 3/3 against both.

## Reading the results

- **The visible neighborhood carries class information on held-out documents.**
  - On `8×8` and `12×12` maps, the masked `BSom` neighbors keep 19–31 % document-vote accuracy, against about 4 % for the same cells shuffled on the grid.
  - With a similar mean number of candidate documents, they beat the K-means centroids nearest to the winning centroid. The planar map wins all 9 paired runs against both bracketing K-means neighborhoods, for both votes.
  - This compares two static navigation graphs on overlapping splits of one corpus. It does not show that the map beats a query-driven choice of clusters, nor that the gap generalizes beyond news20.
- **The spread across runs is large.** The planar `8×8` map ranges from 16.0 % to 29.9 %; one initialization (seed 11 on split 42) gives the highest value. The medians alone hide this, and two medians that happen to be equal (19.36 % for the 3 baseline runs and for all 9 runs) are not a sign of stability.
- **Small maps lose the advantage.** On `6×6`, with about 1,200 candidates per query, `KMeans` at `m=2` (10.29 %) is as good as the planar `BSom` (10.13 %), and the toroidal map is lower (8.10 %). Each grid cell then covers about 3 % of the corpus, and the neighborhood mixes several topics.
- **Planar and toroidal maps are close.** With the cell-vote ties broken, neither grid is consistently ahead: the toroidal map's median is higher on `8×8` (20.14 % vs 18.23 %), lower on `12×12` (27.20 % vs 31.60 %), and its per-run results overlap the planar ones.
- **`MiniBatchKMeans` is not a fair browsing baseline here.** With 8 iterations its clusters are very unbalanced: the largest cluster holds 2,648 training documents on `8×8` (median), against 804 for `KMeans`. Its single nearest centroid already brings about 1,500 candidate documents, more than twice the `BSom` neighborhood, and its neighbor accuracy stays between 3 % and 7 %, close to the shuffled grid.

## Run

The benchmark needs `sparse_som` 0.7.0 or later. The 0.6.2 release on PyPI (tag `0.6.2`, commit `51a766b`) is too old: its `BSom` takes neither `seed` nor `toroidal`. Before 0.7.0, the development version also reported `0.6.2`, as in the environment above. The script checks this and stops with the install command. To reproduce the results above exactly, install the engine of the commit named there.

1. Check out the commit to test. The results above use script `040f6d1` and engine `054ce4f`.
2. Install the engine from that checkout, with the dependencies: Python ≥ 3.9, a C++11 compiler (with OpenMP for multithreading), `numpy`, `scipy` and `scikit-learn`. The versions above are the tested ones.

   ```bash
   python3 -m pip install ./python scikit-learn threadpoolctl
   ```

3. Run the benchmark with that installation, outside `python/` so that the installed package is imported:

   ```bash
   OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 python/examples/news20_neighborhood_benchmark.py --json out.json  # full (about 90 s)
   python3 python/examples/news20_neighborhood_benchmark.py --quick                                                  # 8x8, split 42 only
   python3 python/examples/news20_neighborhood_benchmark.py --quick --shuffles 5                                     # smoke test, as in CI
   ```

The JSON output records, under `env.engine_provenance`, the imported `sparse_som` package and native extension files and the version.

- **Engine commit.** It is recorded only when an installed distribution lists these very files, with the hashes of its `RECORD`, and pip recorded a VCS commit for it in `direct_url.json`.
- **When it stays `null`.** `commit_status` says why. Typical cases:
  - a local install (`pip install ./python` records only a path);
  - a copy or an in-place build imported from `PYTHONPATH`, even in front of a VCS install, whose record describes other files;
  - files changed since the install.
- **The script's own commit** (`env.script_revision`) does not identify the compiled engine.

To record the engine commit as well, install it from git:

```bash
python3 -m pip install "git+https://github.com/yoch/sparse-som@<commit>#subdirectory=python"
```

Set `OMP_NUM_THREADS` (`sparse_som` and scikit-learn) and `OPENBLAS_NUM_THREADS` (BLAS) to fix the thread counts. The JSON records both and the thread pools that `threadpoolctl` sees.

For each release, the `release platforms` workflow runs the helper tests and a quick run on Linux, macOS and Windows:

```bash
python3 -m pytest python/examples/test_news20_neighborhood_benchmark.py
```
