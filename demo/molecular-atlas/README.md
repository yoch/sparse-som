# Molecular Fingerprint Atlas (`sparse-som` CPU Demo)

Interactive 2D Self-Organizing Map (`12×15` **toroidal** rectangular `BSom`) trained on CPU over **3,073 unique clinical small molecules** from **ChEMBL_37** using 2048-bit Morgan fingerprints (radius 2).

**Live demo: <https://yoch.github.io/sparse-som/molecular-atlas/>**

In the demo you can:
- click cells;
- inspect RDKit 2D structure drawings of each cell's exemplars (the 3 compounds closest to the cell prototype in Euclidean distance);
- search by drug name or ChEMBL ID;
- navigate across the wrap-around borders of the torus.

The page is built by the [`pages` workflow](../../.github/workflows/pages.yml) and not stored in the repository. To build it locally, see [Regeneration](#regeneration).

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
- **Measured cost:** **0.29 s** training time (0.30 s wall time) and **10 MiB** peak RSS of the `sparse-bsom` process, on a 4-CPU Linux x86_64 machine. The Pages build records its own timings on the GitHub runner.
- **Map quality:**
  - `176 / 180` occupied cells (empty cells are marked in the UI);
  - held-out QE = `5.268`, toroidal held-out TE = `0.4114` (reference TE = `0.3702`);
  - BMUs and both errors are computed with `sparse_som.FrozenProjector`.
- **Control:** a torus has no edge. Cells on the first or last rows and columns of the array hold as many molecules on average (`12.98` molecules/cell) as the others (`13.92`).
- **Chemical locality:**
  - mean pairwise Tanimoto is `0.2429` within a cell and `0.1405` across adjacent cells, vs `0.0965` globally (`2.52×` / `1.46×`);
  - Bemis–Murcko scaffold pairs co-locate within a `+1`-ring neighborhood `24.05 %` of the time, and in the same cell `9.36 %` of the time (19,178 pairs).

## Held-out exact binary Tanimoto evaluation

Training uses **Euclidean distance** (`BSom`). Retrieval is evaluated with **exact binary Tanimoto similarity**: 615 held-out queries against the 2,458 reference compounds (mean true top-1 Tanimoto = `0.5159`).

Recall@k is the fraction of a query's k nearest reference molecules that are among its candidates. The molecules strictly more similar than the k-th one count one each. The molecules tied with the k-th one share the remaining places, so a tied candidate never stands in for a missed, more similar one. This is the best recall over the admissible sets of k nearest neighbors. [`retrieval_metrics.py`](retrieval_metrics.py) computes it, and [`test_retrieval_metrics.py`](test_retrieval_metrics.py) checks it against an enumeration of these sets.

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
| PCA-2D quantile grid (`12×15`): winning + 8 neighbors | 125.6 | 124 | 5.11 % | 56.10 % | 43.25 % | 37.93 % |

K-means starts from 180 distinct reference rows drawn with the split's generator, not from the BSom's initial codebook.

- **At about 3 % of the library:** the winning cell and its 4 neighbors beat the shuffled placement of the same cells (+8.1 points Recall@1, +11.8 points Recall@10) and the winning K-means cluster (+5.5 / +5.5 points).
- **At 5 to 7 %:** K-means is not beaten. Its 2 nearest clusters (6.6 %) reach 79.5 % Recall@1, against 76.8 % for the winning cell and its 8 neighbors (5.3 %).
- **What the map adds:** neighboring cells hold similar molecules. Compared with a shuffled grid, the 8 neighbors raise Recall@1 from 65.3 % to 76.8 %, and the map beats a PCA-2D grid of the same size by 20.7 points of Recall@1.

## Regeneration

This needs Python 3 with `numpy`, `scipy`, `rdkit` and the `sparse_som` package (`pip install ./python`), plus a C++11 compiler. `make -C src mk-bsom` is run automatically if the CLI is missing.

```bash
python3 demo/molecular-atlas/build_atlas.py                 # offline, from the committed TSV
python3 demo/molecular-atlas/build_atlas.py --fetch         # re-fetch the TSV from the ChEMBL API
python3 demo/molecular-atlas/build_atlas.py --out _site/x   # write the page elsewhere
```

The script rewrites `metrics.json` and writes `index.html`. That page is ignored by git.

The recall tests need only `numpy` and `pytest`; the `pages` workflow runs them before each build:

```bash
python3 -m pytest demo/molecular-atlas
```

## License

The molecule data (`chembl37_phase3_small_molecules.tsv`) and the generated page, including its structure drawings, are derived from ChEMBL. They are licensed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), with attribution to ChEMBL (EMBL-EBI). `build_atlas.py` is part of sparse-som and is licensed under the GPLv3, like the rest of the repository.
