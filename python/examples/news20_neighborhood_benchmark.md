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
- **Calibration:** training labels give each cell its per-class document counts.
- **Neighbors, with the winning cell masked:**
  - `BSom`: the edge-sharing grid cells, at most 4 on the planar grid and exactly 4 on the toroidal one;
  - K-means: the `m` nearest other centroids of the winning centroid, for `m = 1…6`.
- **Two votes:**
  - **document vote:** the training label counts are summed over the neighbor cells;
  - **cell vote:** each occupied neighbor cell votes once for its majority class. With 4 neighbors this vote is tied for many queries (44–90 % of them, depending on the map). Ties are broken by the document counts of the tied classes, then by the lowest class index.
- **Empty neighborhoods:** a query whose neighbors hold no training document counts as an error.
- **Shuffled control:** the same `BSom` cells are placed at random on the grid, averaged over 100 placements per run.
- **Candidate-matched comparison:** per run, `BSom` is compared with the two K-means neighborhoods whose mean candidate counts bracket its own: `m_lo`, the largest `m` with fewer candidates, and `m_hi`, the smallest `m` with more. Both comparisons use the same split and initialization. The tables give the number of runs `BSom` wins.

Values are given as the median over runs, with the range in brackets. The winning-cell column gives each method's accuracy once, in its first row.

## Environment

- Linux x86_64 with 4 CPUs, `OMP_NUM_THREADS=2`.
- Python 3.13.18, `sparse_som` 0.6.2, `numpy` 2.5.5, `scipy` 1.18.1, `scikit-learn` 1.9.1.
- Full benchmark: 80.6 s.
- Peak RSS of **the whole Python process** (dataset, scikit-learn models and every run): 457 MiB.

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
  - With a similar number of candidate documents, they beat the nearest K-means centroids. The planar map wins all 9 paired runs against both bracketing K-means neighborhoods.
- **The spread across runs is large.** The planar `8×8` map ranges from 16.0 % to 29.9 %; one initialization (seed 11 on split 42) gives the highest value. The medians alone hide this, and two medians that happen to be equal (19.36 % for the 3 baseline runs and for all 9 runs) are not a sign of stability.
- **Small maps lose the advantage.** On `6×6`, with about 1,200 candidates per query, `KMeans` at `m=2` (10.29 %) is as good as the planar `BSom` (10.13 %), and the toroidal map is lower (8.10 %). Each grid cell then covers about 3 % of the corpus, and the neighborhood mixes several topics.
- **Planar and toroidal maps are close.** With the cell-vote ties broken, neither grid is consistently ahead: the toroidal map's median is higher on `8×8` (20.14 % vs 18.23 %), lower on `12×12` (27.20 % vs 31.60 %), and its per-run results overlap the planar ones.
- **`MiniBatchKMeans` is not a fair browsing baseline here.** With 8 iterations its clusters are very unbalanced: the largest cluster holds 2,648 training documents on `8×8` (median), against 804 for `KMeans`. Its single nearest centroid already brings about 1,500 candidate documents, more than twice the `BSom` neighborhood, and its neighbor accuracy stays between 3 % and 7 %, close to the shuffled grid.

## Run

```bash
python3 python/examples/news20_neighborhood_benchmark.py                  # full benchmark (about 80 s with 2 threads)
python3 python/examples/news20_neighborhood_benchmark.py --quick          # 8x8, split 42 only
python3 python/examples/news20_neighborhood_benchmark.py --json out.json  # also write every per-run value
```

The script needs `scikit-learn` in addition to `sparse_som`. Set `OMP_NUM_THREADS` to fix the thread count of both libraries.
