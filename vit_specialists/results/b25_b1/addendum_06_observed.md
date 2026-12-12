# B25/B1 addendum 06: observed differences in Part A run 2 (job 63787, node g002, 2026-12-09)

Written after Part A passed and before Part B (the lock and the test) started. This file is not part of the hashed set.
The numbers come from `check8/check_folds.json`, `check_resencl.json`, `check_features_00.json`,
`check_downstream.json`, `score_checks.json` and `lwcheck.json`.

| Check | Rule (addendum 06) | Observed worst case |
|---|---|---|
| Fold masks (8 scans × 5 folds) | ≤ max(10 voxels, 0.05 %) | 2 voxels (4.4e-5); 13 voxels in total over 40 masks |
| 5-fold mean | ≤ 1e-3 | 0.00049 (one float16 step) |
| ResEnc L masks (extension) | ≤ max(10 voxels, 0.05 %) | 2 voxels (1.2e-5); 1 and 2 voxels on 2 of 8 scans |
| Features from stored inputs (nnU-Net base) | equal (1e-6), same count | equal; 35 vs 35 components |
| Rerun-dependent features (recorded only) | none | nnU-Net base: fold_prob_mean 5.6e-5. ResEnc L base: 37 vs 37 components, all matched; volume ±1 voxel; base_prob_max 0.00049 |
| Keep/remove decisions (R1, R2, R4–R7, R9) | identical | **identical** |
| R-row per-scan Dice and lesion-wise Dice | ≤ 2e-3 | 1.8e-5 (R3); 3.7e-6 (R8, R9); 0 for every other row |
| R0 vs B24 | ≤ 1e-9 | 0 |
| Feature matching vs official lesion-wise | ≤ 1e-9 | 0 |
