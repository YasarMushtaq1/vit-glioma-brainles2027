# B25/B1 addendum 05 — §8 freeze (2026-12-07)

Written **after** all validation results (R0–R9) and **before** any B1 step reads a test scan. It freezes everything
the one pre-declared test run uses. No official-validation submission is made (addendum 04).

## Frozen rules and models (fit on all 204 validation scans; never refit)

| File | SHA-256 | Content |
|---|---|---|
| `val/patient/refit_all204.json` | `42c25a168f8e6676583060986d911fdae26e6b8327fcc9c2a776ebc1e9f2f242` | nnU-Net base, per region: d̂ (4 size bins), m̂, and the logistic models S+N+F+V (R4, R7), S+N+F (R5), S+N+V (R6). Each model stores its feature list, scaler mean and scale, coefficients and intercept. |
| `val_resencl/patient/refit_all204.json` | `2d3fda2abff719da216afed54748e85698d745003cecc1608747ac23fbfb781c` | ResEnc L base (R9): d̂, m̂, S+N+F+V model |

Regularisation strength C was chosen by inner patient-grouped cross-validation (addendum 03):

| Base | ET | TC | WT |
|---|---|---|---|
| nnU-Net, all sets | 0.1 | 1 | 0.1 |
| ResEnc L | 0.1 | 1 | 0.1 |

All models are logistic; none is a constant fallback.

**Rules without fitted parameters:**
- R1: Ferreira size thresholds (WT 250 / TC 150 / ET 100 voxels), largest component kept.
- R2: remove components overlapped by fewer than 3 of the 5 folds; largest kept for TC/WT.
- R3: nnU-Net region decoding of the 5-fold mean.
- R7: remove eligible components with q > 0.5.
- R4–R6, R9: the §5 rule (`b1_verifier.rule`, unchanged).

## Validation results being frozen (out-of-fold, patient-grouped; `val/b1_val_table.json`, SHA-256 `c3a49275…`)
- **Claims 1 and 2:** not supported. All 6 tests have Holm-9 p = 1; R4 is below R1 in every region.
- **Claim 3:** fails (ET −0.0026, TC −0.0022).
- **Claim 4:** R9 vs R8 is significant for WT (+0.063, Holm-9 p = 1e-5). ET (+0.012) and TC (+0.018) are not.
- **ResEnc L:** below nnU-Net primary (mean Dice 0.9212 vs 0.9283; lesion-wise 0.8295 vs 0.8412).

## Test run
Pipeline and safeguards: `b1_test_plan.md`. Code: `b25/b1_test.py`, `b25/b1_test_infer.py`, `slurm/b1_test.sbatch`.
Their hashes, and those of every imported validated script, are in `addendum_05_hashes.sha256`, written together with
this file. `b1_test.py setup` records them in `results/b25_b1/test/config.json`; `lock` refuses to start if any of them
changed.

Every §6 row is reported on test, as secondary to validation and on a previously opened set. Nothing is fit or selected
on test.
