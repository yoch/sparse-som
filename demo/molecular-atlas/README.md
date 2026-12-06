# Molecular Fingerprint Atlas (`sparse-som` CPU Demo)

Interactive 2D Self-Organizing Map (`12×15` **toroidal** rectangular `BSom`) trained on CPU over **3,073 unique clinical small molecules** from **ChEMBL_37** using 2048-bit Morgan fingerprints (radius 2).

Open [`index.html`](index.html) directly in any browser (no local build or server required) to click cells, inspect RDKit 2D structure drawings of cell exemplars (closest compounds to each prototype in Euclidean distance), search by drug name or ChEMBL ID, and navigate seamlessly across wrap-around toroidal borders.

## Dataset Provenance & Standardization

- **Source & License**: [ChEMBL_37](https://www.ebi.ac.uk/chembl/) (released `2026-05-01`, EMBL-EBI), licensed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
- **Selection rule**: `molecule_type = 'Small molecule'`, `max_phase >= 3`, non-null `canonical_smiles`, ordered by `molecule_chembl_id` (4,424 raw compounds).
- **Committed file**: [`chembl37_phase3_small_molecules.tsv`](chembl37_phase3_small_molecules.tsv) (SHA-256: `ef87f6032539e168a315d69cb8f517c8b7b3aa197dc1de144ff0a62e8afc9e35`).
- **RDKit standardization (`2026.09.3`)**: `LargestFragmentChooser` → `Uncharger` → `SanitizeMol` → canonical isomeric SMILES; filter `6 <= heavy_atoms <= 80` and `MW <= 1000` (195 filtered); deduplicate by standardized SMILES keeping lowest ChEMBL ID (1,156 duplicates removed → **3,073 unique compounds**).
- **Split & Fingerprints**: deterministic 80/20 split (`seed=42`) after deduplication (**2,458 reference** / **615 held-out queries**); CSR binary Morgan fingerprints (`radius=2`, `fpSize=2048`).

## CPU Training Setup & Topology Diagnostics

- **Engine**: native `sparse-bsom` (`-y 12 -x 15 -d 2048 -n 8 -W -I -S 42 -T 40 -r 6.0 -R 0.5 -s 0.3`, toroidal `RECT` topology, native data-based prototype initialization, `OMP_NUM_THREADS=2`).
- **Measured cost**: **0.275 s** training time (0.288 s wall time), **112.0 MiB** peak RSS on 2 CPU cores.
- **Map quality**: `176 / 180` occupied cells (empty cells clearly marked in the UI), held-out QE = `5.268`, toroidal held-out TE = `0.4114` (reference TE = `0.3702`).
- **No border effect**: mean occupancy on boundary cells (`12.98` mols/cell) matches interior cells (`13.92` mols/cell).
- **Chemical locality**: mean pairwise Tanimoto is `0.2429` intra-cell and `0.1405` across adjacent toroidal cells vs `0.0965` globally (`2.52×` / `1.46×`); Bemis–Murcko scaffold pairs co-locate within a `+1`-ring neighborhood `24.05 %` of the time (`9.36 %` same cell across 19,178 pairs).

## Held-Out Exact Binary Tanimoto Evaluation

Training uses **Euclidean distance** (`BSom`); retrieval is evaluated with **exact binary Tanimoto similarity** on the 615 held-out queries against the 2,458 reference compounds (mean true top-1 Tanimoto = `0.5159`):

| Strategy | Mean cands | Median cands | % of library | Recall@1 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Toroidal `BSom` — winning cell alone | 18.3 | 17.0 | 0.74 % | **63.41 %** | 49.95 % | 42.36 % |
| Toroidal `BSom` — winning + 4 orthogonal neighbors | 75.5 | 76.0 | 3.07 % | **72.52 %** | **62.54 %** | **55.51 %** |
| Toroidal `BSom` — winning + 8 Moore neighbors | 131.3 | 134.0 | 5.34 % | **76.75 %** | **68.68 %** | **63.14 %** |
| Shuffled grid — winning + 4 neighbors (50× avg) | 72.66 | 72.04 | 2.96 % | 64.28 % | 51.16 % | 43.77 % |
| Shuffled grid — winning + 8 neighbors (50× avg) | 127.1 | 126.86 | 5.17 % | 65.02 % | 52.26 % | 45.03 % |
| K-means (`K=180`) — winning cluster | 71.5 | 50.0 | 2.91 % | 66.83 % | 58.31 % | 50.08 % |
| K-means (`K=180`) — 5 nearest centroids | 416.1 | 427.0 | 16.93 % | 89.27 % | 82.73 % | 77.76 % |
| PCA-2D quantile grid (`12×15`) — winning + 8 neighbors | 125.6 | 124.0 | 5.11 % | 55.12 % | 43.09 % | 37.72 % |

At the ~3 % candidate budget, toroidal `BSom` (winning + 4 neighbors) outperforms both the shuffled-grid placement (**+8.2 pts Recall@1**, **+11.7 pts Recall@10**) and K-means' winning cluster (**+5.7 pts Recall@1**, **+5.4 pts Recall@10**). At ~5.3 % budget, winning + 8 neighbors reaches **76.75 % Recall@1** and **63.14 % Recall@10**, outperforming PCA-2D by **+21.6 pts Recall@1** and **+25.4 pts Recall@10**.

## One-Command Regeneration

Requires Python 3 with `numpy`, `scipy`, `rdkit`, and a C++11 compiler (`make -C src mk-bsom` is invoked automatically if needed):

```bash
python3 demo/molecular-atlas/build_atlas.py          # offline from committed TSV
python3 demo/molecular-atlas/build_atlas.py --fetch  # re-fetch from ChEMBL API
```
