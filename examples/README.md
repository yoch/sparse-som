# `news20` Neighborhood Class-Survival Benchmark (#28)

Reproducible benchmark measuring how much class information survives in **neighboring cells** when the winning prototype is masked, separating the **browsing value of the 2D SOM topology** from winning-prototype classification.

## Dataset & Preprocessing

- **Corpus**: [`datasets/news20.scale`](../datasets/news20.scale) (`15,935` documents, `62,061` features, `1,272,569` nonzeros, `20` classes, LIBSVM 1-based format; input rows are already L2-normalized to `1.0`).
- **Loading**: `sklearn.datasets.load_svmlight_file(..., zero_based=False, dtype=np.float32)` → canonical `float32` CSR (sorted indices, duplicates summed).
- **Paired protocol**: stratified 80/20 split (`12,748` train / `3,187` test), `K = H × W` distinct training documents sampled without replacement as shared initial prototypes for `BSom` (planar `RECT`), `BSom` (toroidal `RECT`), `KMeans` (Lloyd), and `MiniBatchKMeans`, trained for 8 epochs / up to 8 iterations.
- **Evaluation**: training labels calibrate each cell; on held-out test documents, the winning cell is masked and neighbors vote (both **document-weighted** label counts and **cell-unweighted** majority votes). For `BSom`, neighbors are edge-sharing grid cells (`≤ 4` planar, `4` toroidal); for `KMeans`/`MiniBatchKMeans`, neighbors are the nearest non-winning centroids to the winning centroid (static browsing graph), reported both at `m = 4` and at matched candidate document count. Shuffled control averages 100 random grid placements per run.

## Environment & Measured Results (`sparse_som 0.6.2`, `OMP_NUM_THREADS=2`)

Measured on Linux x86_64 (`Python 3.11.2`, `numpy 2.1.3`, `scipy 1.15.2`, `scikit-learn 1.9.1`, 2 CPU threads, peak RSS `520.1 MiB`, total runtime `98.9 s`).

### Baseline `8×8` (`split=42`, seeds `11 / 22 / 33`, 8 epochs)

| Method | Win med % | Nbr doc-vote med % | Nbr cell-vote med % | Mean cands | Train (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `BSom` planar (`≤ 4` grid nbrs) | 37.34 | **19.36** | 13.87 | 706.7 | 0.461 |
| `BSom` toroidal (`4` grid nbrs) | 35.99 | **20.08** | **18.61** | 834.2 | 0.445 |
| Shuffled `BSom` (100× avg) | — | 3.91 | 4.51 | 706.7 | — |
| `KMeans` (4 nearest centroids) | 37.75 | 13.43 | 11.33 | 1567.4 | 0.832 |
| `KMeans` (cand-matched `m=2`) | — | 14.84 | — | 861.1 | — |
| `MiniBatchKMeans` (4 nearest) | 26.98 | 4.52 | 4.71 | 4807.3 | 0.963 |

### Multi-Split `8×8` (`splits 42 / 43 / 44 × seeds 11 / 22 / 33` = 9 runs)

| Method | Win med % | Nbr doc-vote med % | Nbr cell-vote med % | Mean cands | Train (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `BSom` planar (`≤ 4` grid nbrs) | 36.90 | **19.36** | 13.52 | 682.4 | 0.566 |
| `BSom` toroidal (`4` grid nbrs) | 35.99 | **19.33** | **14.47** | 813.9 | 0.563 |
| Shuffled `BSom` (100× avg) | — | 3.91 | 4.49 | 682.4 | — |
| `KMeans` (4 nearest centroids) | 37.65 | 13.43 | 9.29 | 1609.1 | 1.021 |
| `KMeans` (cand-matched `m=1`) | — | 13.87 | — | 649.1 | — |
| `MiniBatchKMeans` (4 nearest) | 26.98 | 4.52 | 4.71 | 5146.5 | 1.708 |

### Map Resolution Scaling (`split=42`, seeds `11 / 22 / 33`, 8 epochs)

| Grid | `BSom` planar nbr % (cands) | `BSom` toroidal nbr % (cands) | Shuffled % | `KMeans` 4-nbr % (cands) | `KMeans` matched % (cands) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `6×6` (36) | **10.13** (1156) | 8.10 (1414) | 3.55 | 8.35 (2377) | 10.29 (1333) |
| `8×8` (64) | **19.36** (707) | **20.08** (834) | 3.91 | 13.43 (1567) | 14.84 (861) |
| `12×12` (144) | **30.94** (338) | **29.49** (362) | 4.36 | 20.99 (1118) | 19.92 (311) |

## Run

```bash
python3 examples/news20_neighborhood_benchmark.py          # full benchmark
python3 examples/news20_neighborhood_benchmark.py --quick  # baseline 8x8 split=42 only
```
