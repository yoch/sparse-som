# Chirality experiment: protocol (written before any result)

**Question:** what changes in the exact search when the Morgan fingerprint encodes chirality? The experiment describes the changes. It does not rank the two fingerprints on a recall measured against either of them.

## Fixed parameters

- **Molecules:** the historical profile, 3,073 standardized molecules (`../../molecular-common/molecules.py`), unchanged.
- **Fingerprint A (current):** RDKit `2026.09.3` `GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)`, binary.
- **Fingerprint B:** the same with `includeChirality=True`. Nothing else differs: same molecules, same standardization, same radius, size and generator.
- **Search:** the contract of `search_core.js`:
  - every other molecule of the catalogue is eligible;
  - Tanimoto, compared unrounded;
  - ties broken by increasing ChEMBL ID;
  - k = 10.

## Case sets, defined before the run

1. **Stereoisomer groups:** all molecules whose standardized SMILES become identical once stereochemistry is removed (`Chem.RemoveStereochemistry`, canonical SMILES). The groups are enumerated completely; none is selected by hand.
2. **Shared known cores:** five substructures, fixed here as SMARTS. For every molecule that contains a core: the share of its 10 results that contain the same core, under A and under B.
   - steroid (gonane) ring system: `[#6]1~[#6]~[#6]~[#6]2~[#6](~[#6]~1)~[#6]~[#6]~[#6]1~[#6]~2~[#6]~[#6]~[#6]2~[#6]~[#6]~[#6]~[#6]~1~2`
   - penam (penicillin) core: `O=C1CC2SCCN12`
   - cephem (cephalosporin) core: `O=C1CC2SCC=CN12`
   - 1,4-benzodiazepine ring system: `[#6]1~[#6]~[#6]~[#6]2~[#6](~[#6]~1)~[#6]~[#7]~[#6]~[#6]~[#7]~2`
   - 4-quinolone-3-carboxylic acid: `O=C(O)c1cn(*)c2ccccc2c1=O` (written with any atom on the nitrogen: `O=C([OX2H1,OX1-])c1c[#7]c2ccccc2c1=O`)
3. **Molecules whose results change:** every molecule, for each of these:
   - its 10 results under A and B, as an ordered list and as a set;
   - the number of results replaced.

   The examples shown are the 5 molecules with the most results replaced, ties broken by ChEMBL ID. This rule is fixed here.
4. **Controls that should not change:**
   - Molecules without any stereo element in their standardized SMILES (no chiral tag, no double-bond stereo). Expected: identical bits under A and B.
   - Pairs of two such molecules. Expected: identical scores.

   Any difference is reported as a defect of the expectation.

## Measures and criteria

- Score differences B − A on the pairs above, and the number of identical fingerprints (score 1) between distinct entries under A and under B.
- **Independent criteria,** which do not use either fingerprint:
  - whether the results share the query's core (substructure match);
  - whether they share its computed Murcko scaffold (an empty scaffold never counts as shared);
  - for stereoisomer groups, whether the other members of the group still rank first.
- **Regressions:** molecules whose core-sharing share among the results decreases under B are counted and listed.

## What the experiment will not claim

- That B is "chemically better". Recall of A against B, or B against A, measures agreement only.
- Any chemist's validation: none was done.
- Anything beyond this catalogue, this radius and this size.

## Results (run after the protocol above was committed)

[`chirality.py`](chirality.py) wrote these results to [`chirality_results.json`](chirality_results.json), which holds every list. They come from RDKit `2026.09.3`, on the 3,073 molecules, with k = 10.

**Controls: as expected.**
- The 1,550 molecules without any stereo element have identical bits under A and B.
- None of the 1,200,475 pairs between them changes score.

**Scores.**
- Of the 4,720,128 pairs, 1,892,233 change score: 856,341 increase and 1,035,892 decrease.
- The changes range from −0.552 to +0.110.
- Pairs of distinct entries with identical fingerprints fall from 99 under A to 27 under B.

**Results that change.**

| Results of a molecule, A against B | Molecules |
| --- | ---: |
| Same 10, same order | 1,124 |
| Same 10, other order | 613 |
| At least one result replaced | 1,336 |

- Results replaced, against the number of molecules: 0 → 1,737; 1 → 787; 2 → 297; 3 → 150; 4 → 57; 5 → 28; 6 → 15; 7 → 2.
- 345 of the stereo-free molecules have a result replaced. Their own bits do not change, but the bits of their neighbors with stereo elements do.

**The 5 examples set by the rule** (most results replaced, then ChEMBL ID):
- ixabepilone (`CHEMBL1201752`, 7 replaced) and patupilone (`CHEMBL94657`, 7). Each keeps the other first: 0.760 under A, 0.747 under B. Below that, all their results score under 0.21 under both fingerprints.
- tropicamide (`CHEMBL1200604`, 6), fusidate sodium (`CHEMBL1256987`, 6) and nicergoline (`CHEMBL1372950`, 6). Their results are all under 0.34: small differences in score reorder a long, flat tail.

**Stereoisomer groups.** 69 groups, 141 molecules.
- Under A, every one of the 141 has an identical fingerprint (score 1) with another member of its group, and the other members rank first.
- Under B, 135 of the 141 no longer have an identical fingerprint. The other members still rank first for 136 of the 141. For 5 molecules, another molecule now ranks above a stereoisomer:
  - levobupivacaine (`CHEMBL1200749`): bupivacaine scores 0.804;
  - `CHEMBL1682` and `CHEMBL6068327`;
  - tretinoin (`CHEMBL38`) and isotretinoin (`CHEMBL547`), double-bond isomers: 0.761 between them under B.
- **B does not separate 3 pairs:**
  - cetirizine and levocetirizine (`CHEMBL1000`, `CHEMBL1201190`);
  - the two tedisamil entries (`CHEMBL113461`, `CHEMBL2107378`);
  - amlodipine and levamlodipine (`CHEMBL1200402`, `CHEMBL2111097`).

  A direct test shows that RDKit gives the same bits to R-, S- and unspecified cetirizine with `includeChirality=True`, while the two enantiomers of bupivacaine, or of alanine, differ. This experiment does not explain why.

**Independent criteria** (substructure and computed Murcko scaffold, which use neither fingerprint):

| Core | Molecules with it | Share of results with the same core, A | B | Lower under B | Higher under B |
| --- | ---: | ---: | ---: | ---: | ---: |
| steroid | 191 | 0.985 | 0.985 | 3 | 3 |
| penam | 26 | 0.962 | 0.981 | 0 | 3 |
| cephem | 43 | 0.958 | 0.965 | 0 | 3 |
| 1,4-benzodiazepine | 29 | 0.734 | 0.734 | 0 | 0 |
| 4-quinolone-3-carboxylic acid | 22 | 0.905 | 0.900 | 1 | 0 |

- **Murcko scaffold:** 2,874 molecules have a non-empty scaffold. The share of their results with the same scaffold is 0.166 under A and 0.167 under B: 53 molecules lower under B, 68 higher.
- **Regressions:** the molecules whose core share decreases under B are listed in `chirality_results.json`:
  - steroid: `CHEMBL1418176`, `CHEMBL1751`, `CHEMBL4288984`;
  - 4-quinolone: `CHEMBL3990047`.

## Reading

- **Separation:** encoding chirality separates most stereoisomers that A cannot tell apart: 135 of the 141 molecules of the groups lose their identical fingerprint. It does not separate all of them in this RDKit version.
- **Top 10:** B replaces at least one of the 10 results for 1,336 molecules (43 %), and keeps the same 10 in another order for 613 more (20 %). In the five examples set by the rule, the replaced results sit in a flat tail of low scores; this experiment did not measure where the replacements fall for the other molecules.
- **Shared cores and scaffolds:** the changes are small and go both ways. The two β-lactam cores gain slightly; the steroid core is even; the quinolone core loses one molecule.
- **Conclusion:** none of this shows that B is chemically better or worse. It shows what B changes. A choice between A and B would depend on whether stereoisomers should be told apart in a given use. No chemist reviewed these results.
- **Limits:**
  - one catalogue, one radius and one size;
  - five cores chosen in advance;
  - descriptive criteria;
  - the unexplained cetirizine case.
