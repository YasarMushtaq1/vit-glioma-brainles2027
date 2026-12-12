# B25/B1 addendum 03: patient-grouped cross-validation on validation (2026-12-06)

Written before any verifier feature, model or result exists. The validation fold maps (job 61178) had not finished when
this was hashed.

## Change
Owner's instruction (2026-12-06): cross-validate the verifier on validation **grouped by patient**.

- **Pre-declaration §2:** 5-fold CV over scans, sorted case IDs, scan i → fold i mod 5.
- **Problem with that rule:** validation holds 204 scans of 182 patients. 22 patients have two scans (44 scans), and the
  pre-declared rule puts each of the 22 pairs in different folds. The verifier would then be fit on one scan of a patient
  and tested on that patient's other scan, which overstates the out-of-fold result.
- **New primary rule:**
  - Patient = the 5-digit BraTS subject ID.
  - Sorted unique patient IDs; patient k → fold k mod 5. All scans of a patient share a fold.
  - The inner cross-validation that chooses C uses the same patient folds (the 4 training folds of each outer split).
  - The d̂ / m̂ tables are fit on the training folds only.
- **Sensitivity:** the pre-declared rule (scan i → fold i mod 5) is also run and reported, labelled as the pre-declared
  scheme with patient leakage.
- **Unchanged:** the final refit on all 204 scans.

Nothing else changes: features, model family, C grid, decision rule, rows and tests are as pre-declared.

## Details fixed now (not specified in the pre-declaration)
1. **d̂ per component:** a true-positive component's lesion Dice is the mean official lesion Dice of the counted (> 50
   voxels) ground-truth lesions it matches. Components that match only uncounted lesions do not enter d̂. An empty size
   bin in the training folds falls back to the region's mean over all bins.
2. **"Inside the base WT mask" (S):** this is the fraction of the component's voxels inside the base WT mask. For the
   nested nnU-Net decoding it is always 1. It is kept as pre-declared; a constant feature has no effect after
   standardisation.
3. **Distance to the largest component (S):** the Euclidean distance transform of the largest component, read at the
   component's rounded centroid (1 mm voxels). It is 0 for the largest component itself.
4. **Number of folds overlapping (F)** and **number of ViT seeds overlapping (V):** a fold or seed counts when its decoded
   region mask shares at least one voxel with the component.
5. **Eligibility:**
   - R1: the largest component of every region is kept, as in `b25_feasibility.py`.
   - R2: the largest component is kept for TC and WT only (§6).
   - R4–R7: as in §4. For TC and WT, the "remove everything" option keeps the largest component.
6. **Masks:** components are removed per region independently, and rows are scored un-nested, as for all internal
   results (paper decision of 2026-12-05). Nesting by extension applies only to the official export.
7. **Wilcoxon:** `scipy.stats.wilcoxon`, two-sided, default zero handling. Holm correction is applied across the full
   pre-declared family of 9 tests once R8/R9 exist. Until then the 6 tests for claims 1 and 2 are reported unadjusted and
   marked provisional.
8. **Logistic regression:** scikit-learn 1.5.0 (b16 env), lbfgs, max_iter 10000.
