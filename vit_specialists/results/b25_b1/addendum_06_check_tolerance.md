# B25/B1 addendum 06: check tolerance for GPU reruns (2026-12-09)

Written and hashed **before resubmitting** the B1 test, after Part A's pipeline check failed. **No test scan has been
read:** there is no lock, and `test_scans_accessed` = 0. The tolerance was set by the owner using **only Part A's
validation output** (the 8 B24 check scans).

## What failed (Part A run 1, job 61635, node g001, 2026-12-07)
`finalize` required the rerun fold masks to equal the stored validation masks exactly. They did not:

| Scan | Voxels differing (folds 0–4) | Stored mask voxels (3 region channels, fold 0) |
|---|---|---|
| BraTS-GLI-00002-000 | 1, 0, 1, 0, 1 | 202,630 |
| BraTS-GLI-00005-000 | 0, 0, 1, 0, 3 | 189,748 |
| BraTS-GLI-00006-000 | 2, 0, 0, 1, 0 | 214,477 |
| BraTS-GLI-00011-000 | 0, 1, 0, 0, 0 | 87,112 |
| BraTS-GLI-00019-000 | 3, 0, 3, 2, 1 | 185,763 |
| BraTS-GLI-00025-000 | 0, 0, 1, 0, 0 | 22,830 |
| BraTS-GLI-00044-000 | 1, 0, 0, 0, 0 | 27,242 |
| BraTS-GLI-00051-000 | 0, 1, 0, 1, 1 | 154,137 |

- **Worst case:** 3 voxels; largest fraction 4.4e-5 (0.0044 %).
- **5-fold mean probability:** max |difference| = 0.00049, one float16 step near 0.5. That is within the unchanged
  1e-3 limit.
- **Cause:** run-to-run GPU nondeterminism (nnU-Net with `torch.compile` and cuDNN autotuning) on the same node and
  with the same code. The stored validation masks came from the same non-deterministic setup.
- The later checks (ResEnc L, features, rows) did not run.

## New check rules (Part A only; the test run is unchanged)
1. **Rerun masks.** For each scan, at most max(10 voxels, 0.05 % of the stored mask's voxels) may differ. Voxels are
   counted over the 3 region channels. This applies to every fold mask; the 5-fold mean stays within 1e-3.
   - **Extension, flagged:** the same rule applies to the ResEnc L masks. They are also a GPU rerun with the same
     settings, so the old exact-equality check would fail for the same reason.
2. **Features.** Features computed only from stored inputs must still equal validation (1e-6, same component count):
   the nnU-Net base masks and probabilities from the B24 check predictions, and the ViT. The features that depend on
   the reruns (the fold features `fold_prob_mean`, `fold_overlap`, `fold_std_mean`; every ResEnc L-base feature) are
   recorded but not tested. Their effect is tested in rule 3.
3. **Downstream check, the one that decides.** A reference set (`check8_ref`) is built from the stored validation
   intermediates only (B25 cache, `folds_val`, `resencl_val`, `val*/components.csv`) and passed through the same frozen
   decisions, rows and scoring. On the 8 scans:
   - the verifier's keep/remove decision for every component (R1, R2, R4–R7, R9) must be identical;
   - every R-row's (R0–R9) per-scan Dice and lesion-wise Dice must be within 2e-3 of the reference rows.

   `check_passed.json` is written only if both hold; `lock` still requires it.
4. **Unchanged:** the exact checks on the cache (truth, nnU-Net masks and probabilities, ViT seed masks); R0 vs B24
   (1e-9); the feature matching vs the official lesion-wise Dice (1e-9); the frozen models; the rows; the report.

The reference chain was tested on the 8 validation scans before hashing (R0 reproduces B24's check row). `downstream`
was self-tested: it passes when the set is compared with itself and fails on a single changed decision.

## Procedure
- Run 1's check outputs are kept, unchanged, as `results/b25_b1/check8_run1_failed/`.
- Part A is rerun from scratch: setup, the reference set, then the full check.
- Part B (lock, then the test) starts only after Part A succeeds (`afterok`).
- Run 2's observed worst-case differences are written to `check8/check_folds.json`, `check_resencl.json`,
  `check_features_*.json` and `check_downstream.json`. They are reported in `addendum_06_observed.md` (written after
  the run; not hashed here).

## Hashes
`addendum_06_hashes.sha256` (written together with this file) holds this file, `b25/b1_test.py` and
`slurm/b1_test.sbatch`. `b1_test.py setup` records all of them in `test/config.json`, and `lock` refuses if any
changed. The `b1_test.py` and `b1_test.sbatch` hashes in addendum 05 are superseded by these. No other file listed
in addendum 05 changed.
