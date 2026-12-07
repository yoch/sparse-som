# Molecular Fingerprint Atlas (`sparse-som` CPU Demo)

The same **3,073 unique clinical small molecules** from **ChEMBL_37** (2048-bit Morgan fingerprints, radius 2) seen in three ways:
- a `12×15` **toroidal** rectangular `BSom` trained on CPU with sparse-som;
- a **PCA-2D** projection;
- a **UMAP-2D** projection (Jaccard distance).

All three are fit on the same 2,458 reference molecules. The page compares what each view keeps, what it loses and what it costs.

**Live demo: <https://yoch.github.io/sparse-som/molecular-atlas/>**

The catalogue is this clinical subset of ChEMBL_37, not all of ChEMBL. The page offers four journeys:
- **Locate a molecule on the map:** search a name or ChEMBL ID among the references and the held-out queries, click a dot in either panel, or open a link `index.html#mol=<ChEMBL ID>`. The molecule is shown in both panels; each panel shows the SOM, PCA, or UMAP with `n_neighbors` 15 or 50.
- **Explore this cell:** the SOM cell of the selected molecule.
  - Its **representatives** are the three references nearest to the cell's prototype, by Euclidean distance (lower = closer).
  - The prototype is a learned vector of 2048 numbers, not necessarily a real molecule.
  - The list of all members, sorted by the same distance, separates the references from the held-out queries.
  - The place of a dot inside a cell carries no extra proximity.
- **Most similar references by Morgan/Tanimoto:** the k most similar references, from an exhaustive comparison with the 2,458 references.
  - The fingerprint is Morgan radius 2, 2048 bits, with chirality not encoded.
  - Every reference tied with the k-th score is listed.
  - Each row gives the reference's SOM cell and its distance on the torus.
- **Compare representations:**
  - for the selected molecule, in a collapsed section: the recall of each view and which of the most similar references each view finds; then the candidates of each view, sorted by Tanimoto similarity computed in the page for every candidate;
  - below the maps, the benchmark on the held-out queries.

From the selected molecule, "Find its neighbors in the whole catalogue" opens the [exact search demo](../molecular-search/) on it. That demo compares the molecule with all 3,073 molecules of the catalogue, without the reference/query split and without any map.

All views share the same color scales: molecular weight, TPSA (topological polar surface area, Å²), H-bond donors, H-bond acceptors, clinical phase, reference or query. The descriptors are computed by RDKit on the standardized structure; they are shown and colored, never added to the fingerprint, and they change neither the maps nor the scores. The card of the selected molecule shows them too, with the ChEMBL IDs merged into it by the deduplication; a `#mol=` link or a search with a merged ID or name (`CHEMBL941`, imatinib) opens the entry that was kept and says so. The U-matrix shading is specific to the SOM.

"Exact" means here an exhaustive comparison under the stated fingerprint and metric, within the stated catalogue. The Tanimoto similarity is the number of bits set in both fingerprints divided by the number set in either. It is not a percentage of shared structure. The members of a cell, or the most similar references, need not share a target, an activity or a pharmacological family.

The page and its drawings are built by the [`pages` workflow](../../.github/workflows/pages.yml) and are not stored in the repository. To build them locally, see [Regeneration](#regeneration).

## Dataset provenance and standardization

- **Source and license:** [ChEMBL_37](https://www.ebi.ac.uk/chembl/) (released `2026-05-01`, EMBL-EBI), licensed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
- **Selection rule:** `molecule_type = 'Small molecule'`, `max_phase >= 3`, non-null `canonical_smiles`, ordered by `molecule_chembl_id` (4,424 raw compounds).
- **Committed file:** [`chembl37_phase3_small_molecules.tsv`](chembl37_phase3_small_molecules.tsv) (SHA-256: `ef87f6032539e168a315d69cb8f517c8b7b3aa197dc1de144ff0a62e8afc9e35`).
- **RDKit standardization (`2026.09.3`):**
  - `LargestFragmentChooser` → `Uncharger` → `SanitizeMol` → canonical isomeric SMILES;
  - filter `6 <= heavy_atoms <= 80` and `MW <= 1000` (195 filtered);
  - deduplicate by standardized SMILES, keeping the first ChEMBL ID in string order (1,156 duplicates removed → **3,073 unique compounds**).
- **Split and fingerprints:** deterministic 80/20 split (`seed=42`) after deduplication (**2,458 reference** / **615 held-out queries**). CSR binary Morgan fingerprints (`radius=2`, `fpSize=2048`).

## CPU training setup and map diagnostics

- **Engine:** native `sparse-bsom` (`-y 12 -x 15 -d 2048 -n 8 -W -I -S 42 -T 40 -r 6.0 -R 0.5 -s 0.3`).
  - Toroidal `RECT` topology.
  - Prototypes initialized from distinct training rows (`-I`).
  - `OMP_NUM_THREADS=2`.
  - Seed 42 gives the reference map, which the page shows and the controls below use. Seeds 43 and 44 enter the comparison.
- **Measured cost:** **0.29 s** training time (0.30 s wall time) and **10 MiB** peak RSS of the `sparse-bsom` process, on a 4-CPU Linux x86_64 machine. The Pages build records its own timings on the GitHub runner.
- **Map quality (seed 42):**
  - `176 / 180` occupied cells (empty cells are marked in the UI);
  - held-out QE = `5.268`, toroidal held-out TE = `0.4114` (reference TE = `0.3702`);
  - BMUs and both errors are computed with `sparse_som.FrozenProjector`.
- **Control:** a torus has no edge. Cells on the first or last rows and columns of the array hold as many molecules on average (`12.98` molecules/cell) as the others (`13.92`).
- **Chemical locality:**
  - mean pairwise Tanimoto is `0.2429` within a cell and `0.1405` across adjacent cells, vs `0.0965` globally (`2.52×` / `1.46×`);
  - Bemis–Murcko scaffold pairs co-locate within a `+1`-ring neighborhood `24.05 %` of the time, and in the same cell `9.36 %` of the time (19,178 pairs).

## Comparison of the SOM, PCA and UMAP views

### Protocol

**Fit on the references only.** The 615 held-out queries are mapped afterwards: by their winning unit (SOM), by the reference mean and axes (PCA), or by `transform` (UMAP). Their properties are never used. Only the queries are scored.

**Configurations:**
- **SOM:** the configuration above, with the Euclidean training distance.
- **PCA:** exact SVD of the centered reference fingerprints. The sign of each axis is fixed.
- **UMAP:** `umap-learn` with the Jaccard distance, which is 1 − Tanimoto on these binary fingerprints. Its settings are `min_dist=0.1` and `compatibility_layout=True` (the 0.5.x pipeline).

The results compare these complete configurations. The SOM learns a Euclidean map and UMAP learns from the evaluation's own similarity.

**Budget matched query by query** ([`comparison.py`](comparison.py)):
- **SOM, at radius r:** the candidates are the references in the cells within Chebyshev distance `r` of the query's winning cell on the torus. Each cell counts once, even where a large radius wraps onto itself.
- **PCA and UMAP:** for each query, B = its number of SOM candidates at that radius. The candidates are the B references nearest to the query in the 2D view. Distances are computed on coordinates rounded to 4 decimals, the ones the page uses. A distance tie is broken by reference order.
- The molecules of a SOM cell are never ordered among themselves, by a jitter or by their Tanimoto similarity to the query.

Recall@k is the tie-aware definition [described below](#held-out-exact-binary-tanimoto-evaluation).

**Runs, fixed before looking at the results, all reported:**
- SOM seeds 42, 43 and 44 (`-S`);
- UMAP `n_neighbors` 15 and 50, each with seeds 42, 43 and 44.

Each projection is evaluated with the budgets of each SOM seed. A value below is a mean over runs, with its min–max:
- SOM: one value per SOM seed;
- PCA: one value per SOM budget vector;
- UMAP: one value per UMAP seed, averaged over the three budget vectors.

The page shows SOM seed 42 and UMAP seed 42, chosen in advance and not as the best image. It recomputes the candidates and the recall of the selected molecule in JavaScript from the exported coordinates and neighbor lists. The build checks the same rules in Python on the exported data for every query, view, radius and k (`atlas_page.verify_payload`). In the browser, `atlasSelfCheck()` compares the page with the evaluation: 29,520 comparisons, 0 mismatches.

### Results (held-out queries, recall in %)

| r | Mean cands (median, p10–p90) | View | Recall@1 | Recall@5 | Recall@10 |
| ---: | --- | --- | ---: | ---: | ---: |
| 0 | 19.0 (18, 10–29) | SOM | **64.0** [63.1–65.2] | 51.2 [50.1–52.5] | 42.9 [42.5–43.5] |
| | | PCA-2D | 27.9 [27.3–28.6] | 16.6 [16.5–16.9] | 13.2 [13.0–13.6] |
| | | UMAP-2D, n=15 | 60.0 [58.9–61.9] | **52.6** [52.3–52.8] | **45.7** [45.3–46.3] |
| | | UMAP-2D, n=50 | 40.6 [39.5–42.3] | 35.5 [34.9–36.8] | 31.8 [31.1–33.1] |
| 1 | 129.3 (132, 97–159) | SOM | 75.7 [74.5–76.8] | 68.5 [68.1–69.0] | 63.1 [62.6–63.4] |
| | | PCA-2D | 62.8 [62.0–63.6] | 48.0 [47.4–48.4] | 42.4 [41.9–42.6] |
| | | UMAP-2D, n=15 | **82.5** [82.0–83.2] | **77.2** [76.8–77.4] | **72.3** [71.3–72.9] |
| | | UMAP-2D, n=50 | 74.5 [73.9–75.0] | 69.0 [68.3–70.4] | 65.4 [64.8–66.3] |
| 2 | 351.1 (356, 289–407) | SOM | 82.7 [81.6–83.6] | 76.8 [76.6–77.3] | 73.0 [72.5–73.2] |
| | | PCA-2D | 84.0 [83.6–84.2] | 71.9 [71.7–72.1] | 66.8 [66.5–67.0] |
| | | UMAP-2D, n=15 | **89.0** [88.6–89.4] | **84.8** [84.4–85.0] | **81.6** [81.3–81.9] |
| | | UMAP-2D, n=50 | 86.3 [85.7–87.3] | 81.8 [80.7–82.6] | 79.3 [78.4–80.2] |
| 3 | 677.4 (683, 594–749) | SOM | 86.1 [84.7–88.1] | 82.2 [81.6–83.2] | 79.2 [78.5–80.2] |
| | | PCA-2D | 93.2 [93.0–93.5] | 87.2 [86.9–87.5] | 83.8 [83.5–84.1] |
| | | UMAP-2D, n=15 | **93.4** [93.3–93.4] | **90.7** [90.6–90.9] | **88.6** [88.2–89.0] |
| | | UMAP-2D, n=50 | 93.0 [92.5–93.4] | 89.7 [89.4–90.0] | 88.2 [87.9–88.5] |

Each radius covers 0.8 %, 5.3 %, 14.3 % and 27.6 % of the library on average. The page also plots recall against budget, with K-means and the shuffled grid as reference points.

These numbers, and every statement below, come from the **reference run**: the committed [`comparison.json`](comparison.json). Other builds of the same protocol can differ for UMAP; see [Reproducibility](#reproducibility).

What the numbers say, in the reference run:
- **UMAP with `n_neighbors=15` is the best view from r=1 on, at every k.**
  - At r=1 it leads the SOM by +6.8 points of Recall@1 and +9.2 of Recall@10.
  - Paired query by query (SOM seed 42 against UMAP seed 42, r=1, Recall@10), UMAP is better for 286 queries, equal for 220 and worse for 109.
- **The SOM keeps the lead only in the winning cell alone (r=0) at Recall@1:** 64.0 against 60.0. This lead is small and uneven: SOM 88 queries better, UMAP 70, 457 equal. At Recall@5 and Recall@10, UMAP n=15 is already slightly ahead at r=0 (+1.4 and +2.8 points).
- **UMAP with `n_neighbors=50` does worse than with 15.** It falls well below the SOM at r=0. At r=1 it is close to the SOM: lower at Recall@1, higher at Recall@10. A plausible reading is that a larger neighborhood graph favors the global layout over the finest local structure, which small budgets depend on. This run does not test that reading.
- **PCA-2D is the weakest view for small budgets** (13 % Recall@10 at r=0) but catches up at large ones. It beats the SOM at Recall@1 from r=2 on, and at every k at r=3. A plausible reading: two linear axes keep a region of similar molecules together, but mix it with others that project to the same place, so many candidates are needed.
- **What the SOM keeps:** a grid in which every cell has neighbors and the borders wrap, at a cost far below UMAP's. Its candidates come in cells, so its budget cannot be tuned finely.

### Cost

From [`comparison.json`](comparison.json), measured on a 4-CPU Linux x86_64 machine with 2 threads, mean [min–max] over the seeds:

| View | Training (2,458 references) | Projection of the 615 queries (one batch) | Warm-up | Peak RSS | Scope |
| --- | ---: | ---: | ---: | ---: | --- |
| SOM | 0.24 s [0.22–0.29] | 0.0015 s | none | 10.1 MiB (training) · 190 MiB (queries) | training: native `sparse-bsom` process; queries: `FrozenProjector` in a Python process |
| PCA-2D | 3.4 s | 0.008 s | none | 414 MiB | Python process (dense float64 matrix, exact SVD) |
| UMAP-2D, n=15 | 12.5 s [11.0–14.9] | 7.4 s [6.4–7.9] | 8.4 s [7.8–9.0] | 422 MiB | Python process, one thread |
| UMAP-2D, n=50 | 12.0 s [11.6–12.6] | 6.7 s [5.1–7.5] | 8.4 s [8.0–8.9] | 426 MiB | Python process, one thread |

**Scopes of the measures:**
- **Separate processes:** each projection runs in its own fresh Python process ([`projections.py`](projections.py) `worker`). Its peak RSS covers the interpreter, the libraries, the fingerprints and the method. About 190 MiB is already there before any fit.
- **SOM training:** the measure covers the native `sparse-bsom` process alone (VmHWM). Its build time is the training time reported by the engine.
- **Projection:** the times map the whole batch of 615 held-out queries at once. For the SOM, that is the 1.5 ms of `FrozenProjector`; UMAP's `transform` of the same batch takes several seconds.
- **UMAP:**
  - before its timed fit, each process runs a warm-up: a fit on 150 synthetic rows and a transform of 50 more. This warm-up compiles numba code, or loads it from numba's cache. It also includes the algorithmic work on those rows, so it is not a pure compilation time;
  - a fixed `random_state` makes UMAP run on one thread.
- **Not timed:** generating the candidates, computing the Tanimoto similarities and selecting the k most similar. These steps belong to the evaluation.
- **The page:** coordinates, cells and similarity lists are computed when the page is built. Selecting a molecule projects nothing. The page only recomputes that molecule's candidates and their Tanimoto scores.

The SOM learns with the Euclidean distance on the fingerprints, and UMAP with the Jaccard distance, whose complement is the Tanimoto similarity used for scoring. These results compare these complete configurations; they are not a general ranking of the methods. These are the costs of this build, not a tuned benchmark.

### Reproducibility

`comparison.json` records:
- the protocol and every per-run result;
- the hashes of the reference and query ID lists and of the fingerprints;
- the versions of the dependencies and the thread settings;
- the script commit and the provenance of the imported `sparse_som` engine.

The results above come from the **reference run**, committed in [`comparison.json`](comparison.json):
- script commit `6229555`, engine installed by pip from commit `d536b67`;
- a 4-CPU Linux x86_64 machine (`Linux-6.18.44-fc-v1300-x86_64-with-glibc2.39`), 2 threads;
- Python 3.13.18, numpy 2.5.5, scipy 1.18.1, umap-learn 0.6.0, pynndescent 0.8.0, numba 0.68.1, llvmlite 0.50.0, scikit-learn 1.9.1, RDKit 2026.09.3.

**The published page shows its own run.** The `pages` workflow runs the whole protocol again on a GitHub runner. The page's tables and curve come from that run, which is stored next to the page (`comparison.json`, `metrics.json`). They are not this file's numbers when the two runs differ.

**Runs compared with the reference** (`results` of `comparison.json`, compared value by value):

| Run | Where | Code | `data`, `protocol` | SOM, PCA | UMAP |
| --- | --- | --- | --- | --- | --- |
| Local rebuilds | same machine type as the reference | `decf5e3`, `086d03b`, `ca83f61`, then the atlas code of `2ad13f3` | identical | identical | identical |
| CI `pages` 47786418813 | GitHub runner, `Linux-7.0.0-1020-azure-x86_64-with-glibc2.43` | `60b3015` (PR merge commit) | identical | identical | identical |
| CI `pages` 47790195611 | same | `3804a86` | identical | identical | identical |
| CI `pages` 47798425251 | same | `086d03b` | identical | identical | identical |
| CI `pages` 47800660098 | same | `f21bbd5` (#46) | identical | identical | **different** |
| CI `pages` 47806005866 | same | `c5b3998` (#47) | identical | identical | **different** |
| CI `pages` 47812937129 | same | `0c8d5c0` (#44) | identical | identical | identical |
| CI `pages` 47813127262 | same | `4d22a5e` (#46) | identical | identical | **different** |
| CI `pages` 47814709252 | same | `a6fac7e` (#47) | identical | identical | identical |

The three differing runs give the same values as one another.

**In the differing runs:**
- all six UMAP runs differ (n=15 and n=50, seeds 42, 43 and 44);
- the SOM and PCA results, the IDs, the fingerprints and the split are the same as in the reference;
- some examples, in % of recall:

| View, radius, k | Reference | Differing CI runs |
| --- | ---: | ---: |
| UMAP n=15, r=0, Recall@1 | 59.98 | 58.61 |
| UMAP n=15, r=1, Recall@10 | 72.33 | 72.10 |
| UMAP n=50, r=1, Recall@10 | 65.35 | 64.13 |
| UMAP n=15, r=3, Recall@10 | 88.58 | 89.08 |
| UMAP n=50, r=3, Recall@1 | 92.97 | 90.99 |
| PCA-2D, r=3, Recall@1 | 93.17 | 93.17 |
| UMAP n=15, r=3, Recall@1 | 93.37 | 93.14 |

In the differing runs, PCA-2D is ahead of UMAP n=15 at r=3 for Recall@1 (93.17 against 93.14). "UMAP n=15 is the best view from r=1 on, at every k" therefore holds in the reference run, not in every run. The SOM's position against UMAP n=15 is the same in all these runs: ahead only at r=0 for Recall@1.

**Cause: not established.**
- The recorded package versions are the same in all these runs.
- The runner platform string is the same in the CI runs that reproduce the reference and in those that do not.
- The atlas code of `2ad13f3`, the same as in `c5b3998`, reproduces the reference locally.
- The #47 code gave the variant values at `c5b3998` and the reference values at `a6fac7e`. Between these two commits, the computation code (`build_atlas.py`, `projections.py`) did not change. What did change is the page template and the alias bookkeeping of `molecules.py`, which leaves the historical records identical; the `data` hashes are the same.
- So neither the recorded versions, nor the platform string, nor the code alone separates the runs. The comparison does not record the runner's CPU model or numba's threading layer.

UMAP runs on one thread with a fixed `random_state` here, but its exact results can still depend on the environment. The committed reference is kept as it is, with this provenance.

### Limits

- **One corpus, one fingerprint and one split.** The ranking of views may differ elsewhere.
- **The training distances differ.** UMAP trains on the evaluation's own Jaccard distance; a SOM trained on a Tanimoto-like distance was not tried here.
- **Small grids of settings.** The SOM settings (grid, epochs, radii) were not tuned for this comparison. UMAP was run with two `n_neighbors` values only.
- **Retrieval of near neighbors is one criterion.** A map is also read for its global layout, which recall does not measure.

## Held-out exact binary Tanimoto evaluation

Training uses **Euclidean distance** (`BSom`). Retrieval is evaluated with the **Tanimoto similarity of the binary fingerprints**, computed exhaustively: 615 held-out queries against the 2,458 reference compounds (mean Tanimoto of the most similar reference = `0.5159`).

Recall@k is the fraction of a query's k nearest reference molecules that are among its candidates. The molecules strictly more similar than the k-th one count one each. The molecules tied with the k-th one share the remaining places, so a tied candidate never stands in for a missed, more similar one. This is the best recall over the admissible sets of k nearest neighbors. [`retrieval_metrics.py`](retrieval_metrics.py) computes it, and [`test_retrieval_metrics.py`](test_retrieval_metrics.py) checks it against an enumeration of these sets. The page applies the same rule to the selected molecule's list of neighbors: when more molecules are tied than there are places left, an unchosen tied molecule is not counted as missed once enough of them are found.

The controls below concern the reference map (SOM seed 42):

| Strategy | Mean cands | Median cands | % of library | Recall@1 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Toroidal `BSom`: winning cell alone | 18.3 | 17 | 0.74 % | 63.74 % | 50.11 % | 42.50 % |
| Toroidal `BSom`: winning + 4 orthogonal neighbors | 75.5 | 76 | 3.07 % | 72.68 % | 62.70 % | 55.72 % |
| Toroidal `BSom`: winning + 8 Moore neighbors | 131.3 | 134 | 5.34 % | 76.75 % | 68.98 % | 63.38 % |
| Shuffled grid: winning + 4 neighbors (50× avg) | 72.66 | 72.04 | 2.96 % | 64.60 % | 51.34 % | 43.93 % |
| Shuffled grid: winning + 8 neighbors (50× avg) | 127.1 | 126.86 | 5.17 % | 65.34 % | 52.45 % | 45.21 % |
| K-means (`K=180`): winning cluster | 71.5 | 50 | 2.91 % | 67.15 % | 58.50 % | 50.23 % |
| K-means (`K=180`): 2 nearest centroids | 162.2 | 167 | 6.60 % | 79.51 % | 71.09 % | 63.85 % |
| K-means (`K=180`): 5 nearest centroids | 416.1 | 427 | 16.93 % | 89.27 % | 82.99 % | 77.95 % |
| PCA-2D quantile grid (`12×15`): winning + 8 neighbors | 125.7 | 124 | 5.11 % | 56.10 % | 43.25 % | 37.93 % |

K-means starts from 180 distinct reference rows drawn with the split's generator, not from the BSom's initial codebook.

The **PCA-2D quantile grid** cuts the PCA plane into `12×15` cells with equal counts along each axis, then takes the query's cell and its 8 neighbors. It is the historical control of this demo. It is not the neighbor search in the PCA cloud of the comparison above, which takes the B nearest references in the plane.

- **At about 3 % of the library:** the winning cell and its 4 neighbors beat the shuffled placement of the same cells (+8.1 points Recall@1, +11.8 points Recall@10) and the winning K-means cluster (+5.5 / +5.5 points).
- **At 5 to 7 %:** K-means is not beaten. Its 2 nearest clusters (6.6 %) reach 79.5 % Recall@1, against 76.8 % for the winning cell and its 8 neighbors (5.3 %).
- **What the map adds:** neighboring cells hold similar molecules. Compared with a shuffled grid, the 8 neighbors raise Recall@1 from 65.3 % to 76.8 %. The map beats the PCA-2D quantile grid of the same size by 20.7 points of Recall@1. It does not beat a nearest-neighbor search in the UMAP-2D plane with the same budget (see above).

## Regeneration

This needs:
- Python 3 with the [demo's dependencies](requirements.txt), which include UMAP and RDKit;
- the `sparse_som` package (`pip install ./python`);
- a C++11 compiler. `make -C src mk-bsom` runs before training, so the native CLI matches the checkout.

UMAP is a dependency of this demo only, not of sparse-som. The loading, standardization, fingerprints, split and drawings come from [`../molecular-common/molecules.py`](../molecular-common/molecules.py), which the exact search demo shares.

```bash
python3 -m pip install -r demo/molecular-atlas/requirements.txt ./python
python3 demo/molecular-atlas/build_atlas.py                 # offline, from the committed TSV
python3 demo/molecular-atlas/build_atlas.py --fetch         # re-fetch the TSV from the ChEMBL API
python3 demo/molecular-atlas/build_atlas.py --out _site/x   # write the page elsewhere
```

The build takes about 3.5 minutes on 2 threads; the six UMAP fits take most of it. It rewrites `metrics.json` and `comparison.json`. It also writes `index.html` and one SVG drawing per molecule in `mol/`: about 1.2 MiB (including the 2048-bit fingerprints, as on-bit lists, from which the page computes Tanimoto scores), plus 41 MiB of drawings that the page loads only for the molecules it shows. Neither is tracked by git. Open `index.html` directly, or serve the directory with `python3 -m http.server`.

The tests cover:
- the recall with ties;
- torus neighborhoods without duplicates;
- budget matching;
- fitting on the references only, with a short UMAP smoke test;
- the coherence of the exported page data.

The `pages` workflow runs them before each build:

```bash
python3 -m pytest demo/molecular-atlas
```

A browser check, run by hand, drives the built page in Chromium with [Playwright](https://playwright.dev/). It checks:
- the search and the selection, with the `#mol=` links, a merged ID included;
- the descriptors on the card and their colorings;
- the cell box: representatives and members by distance to the prototype;
- the synchronization of the two panels and the torus borders;
- the order of the candidates and of the most similar references;
- a 390 px wide screen, with no console error.

It also reruns `atlasSelfCheck()`, which compares the page's recall and Tanimoto scores with the Python ones. [`check_oracle.py`](check_oracle.py) then recomputes every score the check recorded with RDKit, from the standardized SMILES, and the TPSA and H-bond counts of every molecule. The check includes two candidates outside the 10 most similar, whose scores differ, so the order of the candidates does not hold by accident.

```bash
python3 -m http.server -d _site/x 8765 &
node demo/molecular-atlas/browser_check.js http://localhost:8765/ /tmp/atlas-check
python3 demo/molecular-atlas/check_oracle.py /tmp/atlas-check
```

## License

The molecule data (`chembl37_phase3_small_molecules.tsv`) and the generated page, including its structure drawings, are derived from ChEMBL. They are licensed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), with attribution to ChEMBL (EMBL-EBI). `build_atlas.py` is part of sparse-som and is licensed under the GPLv3, like the rest of the repository.
