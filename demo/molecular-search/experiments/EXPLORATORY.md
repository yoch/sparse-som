# Exploratory catalogue profile `exploratory-v1`: criteria (written before any comparison)

The historical profile stays frozen: the 3,073 clinical molecules, their IDs, fingerprints and split. `exploratory-v1` is a distinct, versioned profile. It adds a few targeted series, measured on chosen targets, with compounds beyond the clinical filter. It is not a general ChEMBL download.

## Source

- ChEMBL REST API (`https://www.ebi.ac.uk/chembl/api/data`), checked to serve `ChEMBL_37` (release `2026-05-01`, the version of the historical TSV).
- License: CC BY-SA 3.0. "ChEMBL data is from http://www.ebi.ac.uk/chembl - the version of ChEMBL is chembl_37".

## Series (targets, all `SINGLE PROTEIN`, *Homo sapiens*)

| Series | Target |
| --- | --- |
| ABL1 | `CHEMBL1862` Tyrosine-protein kinase ABL1 |
| BACE1 | `CHEMBL4822` Beta-secretase 1 |
| HMGCR | `CHEMBL402` 3-hydroxy-3-methylglutaryl-coenzyme A reductase |

## Selection rule, per series

1. **Activities:** `target_chembl_id` = the target, `assay_type = B` (binding), `standard_type` IC50 or Ki, `standard_relation` "=", `pchembl_value` not null.
2. **Order:** the activities are read in increasing `molecule_chembl_id`, as the API sorts it (as text).
3. **Molecules:** the first 300 distinct molecules in that order that ChEMBL lists as `Small molecule` with a structure. Any clinical phase is accepted, including none.
4. **Standardization:** the same as the historical profile, with the same size filters. A molecule whose standardized structure is already in the historical profile is not added: the historical entry is kept and is marked as a member of the series. A molecule in two series is added once, marked in both.

## Annotations

The activities are kept in context, one row each:
- molecule, target, assay;
- `standard_type`, relation, value and units, `pchembl_value`;
- document.

They are never aggregated into an "efficacy". The page shows the series a molecule belongs to, and the number of its activity rows in this extract.

## Comparison, at a constant fingerprint (Morgan r2, 2048 bits, achiral, Tanimoto)

The comparison is between the historical profile and `exploratory-v1`:
- **Score distributions:** for the historical molecules, the score of their most similar other molecule, in each profile.
- **Descriptive thresholds:** counts of molecules whose best score is ≥ 0.4, ≥ 0.6 and ≥ 0.8. These thresholds describe; they do not define families.
- **Series better represented:** for the series molecules, their best score in the historical profile, as outside queries, against their best score within `exploratory-v1`, themselves excluded.
- **Cost:** search time per query in the page engine, and the size of the data.

No map is trained on `exploratory-v1`. A larger map would first need an occupancy and budget check.

## If the source fails

The blocker is documented exactly: endpoint, status and time. No data is filled in by other means.

## Results (added after the fetch; the criteria above are unchanged)

The criteria above were committed at `13a9b2e` (2026-12-07 10:30 UTC). The fetch ran at 10:34 UTC.

### Fetch and provenance

- **Source:** the API served `ChEMBL_37`, released 2026-05-01 ([`exploratory_v1_fetch.json`](exploratory_v1_fetch.json)).
- **Errors:** during the fetch, the API answered several requests with HTTP 500 or let them time out. Every failed request was retried and finally succeeded; no row was filled in by other means.
- **Audit:** [`audit_exploratory_fetch.py`](audit_exploratory_fetch.py) read the same activity rows again and lists every molecule seen and not kept, with the reason ([`exploratory_v1_audit.json`](exploratory_v1_audit.json)).

| Series | Rows for the filter (API total) | Rows read | Molecules seen | Kept | Left out before the last kept, and why |
| --- | ---: | ---: | ---: | ---: | --- |
| ABL1 `CHEMBL1862` | 5,055 | 1,000 | 588 | 300 | none |
| BACE1 `CHEMBL4822` | 15,237 | 1,000 | 810 | 300 | none |
| HMGCR `CHEMBL402` | 280 | 280 | 216 | 185 | 31: 22 `Protein` (peptides), 1 `Unknown`, 8 with no molecule type |

HMGCR has only 280 rows that meet the filter, so its series holds 185 molecules, not 300.

**Files** (CC BY-SA 3.0, from ChEMBL_37):
- [`exploratory_v1_series.tsv`](exploratory_v1_series.tsv): 785 molecules, all `Small molecule`;
- [`exploratory_v1_activities.tsv`](exploratory_v1_activities.tsv): 1,099 activity rows, 1,015 IC50 and 84 Ki, from 224 assays and 127 documents.

### Standardization and catalogue

The same standardization as the historical profile was applied (`build_search.py --profile exploratory-v1`):
- 785 molecules fetched; none failed to parse or fell outside the size filters.
- 17 have the standardized structure of a historical molecule. The historical entry is kept and marked as a series member, for example imatinib (`CHEMBL1642`) in ABL1.
- 1 is a duplicate of another fetched molecule.
- **IDs and aliases.** A fetched ID that is already the ID of the kept historical entry, or already one of its merged IDs, adds no alias. Example: `CHEMBL690` was already merged into pravastatin `CHEMBL1144`. Of the 18 duplicates of structure, one adds a new merged ID, from the duplicate among the fetched molecules (`aliases_added` in `build_info.json`). A first build at `c5b3998` listed 11 entries as their own alias and repeated an alias in 6; the counts above were already right.
- **767 molecules are added.** The profile holds 3,840 molecules, against 3,073 in the historical profile.
- **Series members after deduplication:** ABL1 300 (7 historical), BACE1 300 (0 historical), HMGCR 183 (9 historical).

The historical profile itself is unchanged: its IDs, fingerprints and split hashes are the ones recorded by the atlas.

### Comparison (constant fingerprint)

Computed by [`compare_exploratory.py`](compare_exploratory.py) with RDKit's `BulkTanimotoSimilarity` ([`exploratory_v1_comparison.json`](exploratory_v1_comparison.json)).

**The 3,073 historical molecules: best score against the other molecules of each profile.**

| | Historical | exploratory-v1 |
| --- | ---: | ---: |
| Median | 0.534 | 0.537 |
| Best score ≥ 0.4 | 2,115 | 2,124 |
| Best score ≥ 0.6 | 1,256 | 1,265 |
| Best score ≥ 0.8 | 378 | 385 |

- 2,982 historical molecules keep the same best score; 91 get a higher one.
- For most historical molecules, the added series change nothing.

**The series molecules added: their best score against the historical profile (as outside queries), then within exploratory-v1 (themselves excluded).**

| Series (added) | Median, historical | Median, exploratory-v1 | ≥ 0.6, historical | ≥ 0.6, exploratory-v1 | Nearest in the same series |
| --- | ---: | ---: | ---: | ---: | ---: |
| ABL1 (293) | 0.370 | 0.763 | 37 | 253 | 274 |
| BACE1 (300) | 0.275 | 0.795 | 0 | 257 | 279 |
| HMGCR (174) | 0.462 | 0.823 | 22 | 165 | 172 |

"Nearest in the same series" counts the molecules whose highest-scoring other molecule (first in catalogue order on a tie) belongs to the same series.

**Cost:**

| Measure | Historical | exploratory-v1 | Scope |
| --- | ---: | ---: | --- |
| `catalogue.js` | 618 KiB (265 KiB gzip) | 799 KiB (318 KiB gzip) | IDs, names, descriptors, fingerprints |
| Fingerprints alone | 271 KiB | 357 KiB | 16-bit on-bit positions |
| `smiles.js` | 346 KiB | 446 KiB | loaded on demand |
| `activities.js` | none | 114 KiB | loaded on demand |
| New drawings | none | 767 (12.5 MiB) | the historical ones are shared |
| One search, k = 10 | 0.89 ms mean, 0.84 ms median | 1.15 ms mean, 1.10 ms median | Node 22 on the page's engine (`time_search.js`), every molecule as the query, same machine |

The search time grows with the number of molecules: 25 % more molecules, about 30 % more time.

### Reading

- **Series similarity is expected.** The series molecules find close analogues within their own series: at the median, Tanimoto 0.76 to 0.82, against 0.28 to 0.46 in the historical profile. This is what the profile adds: compounds near the clinical molecules of three targets.
- **It comes from a few publications.** Selecting molecules in ChEMBL ID order gathers molecules from few documents. In ABL1 and BACE1, the five largest documents hold about 65 % of the activity rows. Close analogues from one medicinal-chemistry paper make the series dense by construction. A high score inside a series shows that dense series; it does not show better coverage of chemistry in general.
- **Little changes for the historical molecules:** 91 of 3,073 get a higher best score.
- **Limits:**
  - three targets and one ordering rule;
  - the activities are shown in their own context only, and nothing is concluded about activity from a score;
  - no map is trained on exploratory-v1;
  - before a larger SOM is trained on it, the occupancy and the candidate budget need a check.
