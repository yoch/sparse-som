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
