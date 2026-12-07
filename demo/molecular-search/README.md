# Exact similarity search in a ChEMBL_37 clinical catalogue

A static page that compares one molecule of the catalogue with **every other molecule of the catalogue** and lists the highest Tanimoto scores of their Morgan fingerprints. It uses no map, cell, codebook or preselection, no server and no vector database. The scores are computed in the browser, from fingerprints prepared when the page is built.

**Pages:** the `pages` workflow builds the page at `molecular-search/`, next to the [molecular atlas](../molecular-atlas/), and publishes it from `master`.

## What you can do

- **Pick a molecule** by name or ChEMBL ID. The suggestions are taken from the catalogue only. A name or ID removed by the deduplication leads to the entry that was kept, and the page says so: `CHEMBL941` (imatinib) has the same standardized structure as `CHEMBL1642` (imatinib mesylate), so the catalogue keeps `CHEMBL1642`.
- **Read its most similar molecules** in the catalogue: structure, name, ChEMBL ID, Tanimoto score, and the number of bits in common and in either fingerprint.
- **Choose the number of results** (1 to 100). The first results do not change with this number.
- **Filter by a minimum score** (optional). The filter only removes results; it does not define a family. A filter that no molecule meets says so, and gives the highest score.
- **Read the selected molecule's card:** its structure, MW, logP, TPSA, H-bond donors and acceptors, its computed scaffold and how many other molecules share it, and the ChEMBL IDs merged into it. "Source and compared structures" shows, on demand, the SMILES as extracted from ChEMBL and the standardized SMILES that is drawn, fingerprinted and compared.
- **Narrow the molecules compared** (optional), without changing any score:
  - TPSA ≤ a value in Å², H-bond donors ≤ n, H-bond acceptors ≤ n;
  - "same computed scaffold": the molecules whose computed Bemis-Murcko scaffold is identical to the selected molecule's. This is not a substructure search. An acyclic molecule has no scaffold: the filter is then not applied, and the page says so; two acyclic molecules are never counted as sharing a scaffold.

  The results table shows these values next to each score, with the selected molecule's in the headers.
- **Navigate:**
  - "Find its neighbors" makes a result the selected molecule;
  - "Locate on the atlas" opens the [atlas](../molecular-atlas/) on that molecule;
  - from the atlas, "Find its neighbors in the whole catalogue" opens this page on the selected molecule.
- **Share or reload a search:** its state is in the address (`#q=CHEMBL1642&k=10&min=0.5&tpsa=90&hbd=2&hba=8&scaf=1`). The ranking depends only on these values, never on how the page was reached.

## Search contract

- **Catalogue:** the 3,073 standardized molecules of the atlas's historical profile. They are the ChEMBL_37 small molecules with `max_phase >= 3`, a small clinical subset, not all of ChEMBL. Every molecule is eligible, whether the atlas uses it as a reference or as a held-out query: the 2,458/615 split of the atlas plays no part here.
- **Fingerprint:** Morgan, radius 2, 2048 bits, binary, computed by RDKit `2026.09.3`. Chirality is not encoded, so two stereoisomers can have identical fingerprints.
- **Score:** Tanimoto = bits set in both fingerprints / bits set in either, from 0 to 1. It is not a percentage of shared structure. A high score does not mean a shared target, activity or pharmacological family.
- **"Exact":** an exhaustive comparison under this fingerprint and this score, within this catalogue.
- **Exclusion:** only the selected entry is left out. Different entries with identical fingerprints are kept, with a score of 1, and marked "identical fingerprint".
- **Order:** decreasing score, compared unrounded, then increasing ChEMBL ID. Scores are rounded to 3 decimals for display only.
- **The k-th place:** the page shows the first k entries of that order. When more molecules have the same score as the k-th, the page counts them and says that the ChEMBL ID order chose which ones were shown.
- **Filters:** the descriptor and scaffold filters remove molecules from the comparison before the first k are taken; the minimum score removes results. None of them changes a score. The descriptors are computed by RDKit on the standardized structure and are never part of the fingerprint.
- **Errors:** an unknown ID, a catalogue too small to search, an invalid number of results or filter, and missing or inconsistent catalogue data are reported on the page, never turned into an empty result.

[`search_core.js`](search_core.js) implements the contract. [`test_search_core.js`](test_search_core.js) tests it on small catalogues with answers written by hand: ties, identical fingerprints, scores that round alike, an empty filter, catalogues of 0 and 1 molecules, invalid data.

## Exploratory profile `exploratory-v1`

A second, versioned build of the same page, at `molecular-search/exploratory/`. It keeps the 3,073 historical molecules unchanged and adds 767 molecules of three targeted series: ABL1, BACE1 and HMGCR. They are small molecules measured on these targets, in any clinical phase. Its criteria were written before the data was fetched: [`experiments/EXPLORATORY.md`](experiments/EXPLORATORY.md). The page shows each molecule's series and, on demand, its activity rows of the extract (IC50 or Ki in binding assays), each with its assay, value, units, pChEMBL and document. They are never combined into an "efficacy". The added molecules have no position on the atlas.

```bash
python3 demo/molecular-search/experiments/fetch_exploratory.py        # ChEMBL API; already done, files committed
python3 demo/molecular-search/build_search.py --profile exploratory-v1 --out _site/molecular-search/exploratory
```

The build reads only committed files. [`EXPLORATORY.md`](experiments/EXPLORATORY.md) gives the fetch audit, the counts, the before/after comparison at a constant fingerprint, the cost, and the limits. The series are dense because they come from a few publications.

## Chirality experiment

[`experiments/CHIRALITY.md`](experiments/CHIRALITY.md) compares Morgan r2 2048 without and with chirality encoded, on the historical profile, under criteria written before it ran. The page keeps the achiral fingerprint.

## What it does not do

- **No structure input.** Drawing a structure or pasting a SMILES would need a fingerprint engine in the browser that matches RDKit's standardization and fingerprints. That is not implemented or tested.
- **Other fingerprints, scores or catalogues** are not offered.

## Build and data

```bash
python3 -m pip install -r demo/molecular-search/requirements.txt
python3 demo/molecular-search/build_search.py --out _site/molecular-search
```

The build reads the committed ChEMBL extract of the atlas through the shared module [`../molecular-common/molecules.py`](../molecular-common/molecules.py). That module loads, standardizes and deduplicates the extract, and computes the fingerprints and the drawings. The build needs RDKit and numpy only. [`test_search.py`](test_search.py) builds the demo in a process where `sparse_som`, UMAP, numba, scikit-learn and scipy cannot be imported. It also checks that the catalogue has the IDs, fingerprints and split recorded by the atlas build.

The build writes:
- `index.html`, `search_core.js` and `lazy_load.js`, the page. [`lazy_load.js`](lazy_load.js) ties what is loaded on demand to the card that asked for it: an answer that arrives after another molecule was selected, data or error, is dropped; a failed load can be retried;
- `catalogue.js`, the IDs, names, phases, MW, logP, TPSA, H-bond donors and acceptors, a scaffold index and the on-bits of every fingerprint, as 16-bit integers in base64. It is a script, so that the page also opens from the file system;
- `smiles.js`, the source and standardized SMILES, loaded when a card asks for them;
- `mol/<ChEMBL ID>.svg`, one drawing per molecule, loaded only for the molecules shown;
- `build_info.json`, the preparation times and the sizes written.

Duplicates removed by the standardization are listed in `catalogue.js` under the entry that was kept, and shown on its card.

## Measured costs

Measured locally on a 4-CPU Linux x86_64 machine, headless Chromium (Playwright). Each figure has its own scope.

| Step | Measure | Scope |
| --- | --- | --- |
| Preparation (build) | 3.6 s | read, standardize, deduplicate, fingerprint and describe 4,424 rows with RDKit |
| | 0.05 s | write `catalogue.js` and `smiles.js` |
| | 7.1 s | draw 3,073 SVG structures |
| Data written | 618 KiB (265 KiB gzip) | `catalogue.js`; the fingerprints alone are 271 KiB as 16-bit integers |
| | 346 KiB | `smiles.js`, loaded only when a card shows the structures |
| | 41 MiB | 3,073 drawings, loaded on demand (about 14 KiB each) |
| Page, initial load | 11 ms | loading `catalogue.js` from a local server (no network latency) |
| | 7.5 ms | decoding and checking the fingerprints (`makeCatalogue`) |
| | 52 ms | from navigation start to the end of the page's script |
| One search, mean over the 3,073 molecules | 0.18 ms | 3,072 Tanimoto scores |
| | 0.72 ms | keeping the eligible molecules, sorting them and taking the first k |
| One search shown, CHEMBL1642 | 2.1 ms | from the change of address to the updated table, drawings excluded (they load afterwards) |

The browser figures come from one run of the [browser check](browser_check.js) and depend on the machine; the check prints them. Chromium rounds `performance.now()` to 0.1 ms, so the per-search figures are means over the 3,073 searches.

For reference only: RDKit's `BulkTanimotoSimilarity` compares the 615 held-out queries of the atlas with its 2,458 references in 0.12 to 0.16 s here (two runs of [`search_oracle.py`](search_oracle.py)), in a Python process. This is a different task and setting from the page, and from projecting molecules onto a map; it is not comparable with the projection times of the atlas.

No Web Worker is used: a search takes about 1 ms on the main thread. The page never builds a similarity matrix: each search computes one row of 3,072 scores.

## Checks

```bash
python3 -m pytest demo/molecular-common demo/molecular-search
```

The browser check drives the page in Chromium with [Playwright](https://playwright.dev/). It needs the atlas served next to this page, for the links between the demos:
- it runs a search for each of the 3,073 molecules;
- it checks the ranking, the self-exclusion, k, the filter, an identical fingerprint, a tie at the 10th place, an unknown ID;
- it checks the descriptor and scaffold filters, an acyclic molecule with the scaffold filter, an invalid filter, and the source and compared structures loaded on demand;
- when the exploratory profile is built next to the page, it checks its series, activity rows, drawings and atlas links;
- it checks the back button and the links to and from the atlas;
- it checks a 390 px wide screen, with no console error.

[`browser_check_lazy.js`](browser_check_lazy.js) holds the responses of `smiles.js` and `activities.js` and releases them after a change of molecule: an answer, or an error, for the previous molecule must never reach the current card, nor a card without that section, and must leave no console error or unhandled rejection. [`test_lazy_load.js`](test_lazy_load.js) tests the same rules in Node, with answers arriving in the reverse order of the selections. Chromium merges the two identical requests into one, so the browser cannot produce that order.

[`search_oracle.py`](search_oracle.py) then recomputes every one of the 3,073 top-10 lists with RDKit alone. It re-parses the standardized SMILES, and uses RDKit's bit vectors and `BulkTanimotoSimilarity`. It compares the IDs and the order exactly, and the scores to 1e-12. It also recomputes the TPSA, H-bond counts and scaffold groups of every molecule, and the filtered searches the check recorded.

```bash
mkdir -p /tmp/demos && cp -r _site/molecular-search _site/molecular-atlas /tmp/demos/
python3 -m http.server -d /tmp/demos 8766 &
node demo/molecular-search/browser_check.js http://localhost:8766/ /tmp/search-check
node demo/molecular-search/browser_check_lazy.js http://localhost:8766/
python3 demo/molecular-search/search_oracle.py /tmp/search-check
```

## License

The molecule data and the drawings are derived from ChEMBL_37 and licensed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). ChEMBL data is from http://www.ebi.ac.uk/chembl - the version of ChEMBL is chembl_37. The code is part of sparse-som and licensed under the GPLv3.
