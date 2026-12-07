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
