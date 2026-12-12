# B25/B1 addendum 04 — owner's decisions after the validation result; R8/R9 implementation (2026-12-06)

Written **after** the B1 validation run (job 61179: R0–R7, patient-grouped and scan-mod-5) and **before** any R8/R9
result. ResEnc L training (job 60632) was still running when this was written and hashed.

## 1. What was seen
On validation (out-of-fold, patient-grouped CV), claims 1–3 were not supported (`val/b1_val_table_run1.md`):
- **R4 vs R1:** R4 is lower in every region (mean lesion-wise Dice 0.8648 vs 0.8800).
- **R4 vs R5:** no difference (0.8648 vs 0.8674).
- **Claim 3 fails:** R4 − R0 standard Dice is ET −0.0026 and TC −0.0022.
- The scan-mod-5 sensitivity analysis gives the same picture.

Nothing in the method was changed after seeing this.

## 2. Owner's decisions (2026-12-06)
1. **B1 is reported as a negative result.** Finish R8/R9, write the §8 freeze addendum, and run the pre-declared B1 test
   evaluation.
2. **B26 slot 15 is not used for B1.**
   - This is a deviation from pre-declaration §2 and §8, which named the official BraTS 2023 validation submission of R4
     as the primary evaluation. There will be no official-validation number for B1.
   - The B1 evaluations are therefore: validation (out-of-fold; the main result) and our 255-scan test split (secondary,
     "previously opened set").
   - §2 placed the test run "after the official submission". Since there is none, the test run takes place after the §8
     freeze addendum.
3. Nothing is selected from the test results. All §6 rows are reported.

## 3. R8 and R9 implementation (fixed now, before any R8/R9 result)
- **R8 = ResEnc L:**
  - Dataset251, fold 0 (validation = fold 0's held-out set, checked against `splits_final.json`), `checkpoint_best.pth`,
    mirroring, nnU-Net defaults (`b25/b1_resencl_infer.py`).
  - The probabilities are moved into our evaluator space with the same loader as the fold maps (`b1_fold_stream.probabilities`).
  - nnU-Net's region decoding of them must equal ResEnc L's own exported label map (0 voxels per scan), or the run aborts
    (`b25/b1_resencl_val.py`).
  - Kept per scan: probabilities (float16) and the decoded masks.
- **R9 = ResEnc L + B1:**
  - **Features:** the pre-declared S+N+F+V features, computed on the 26-connected components of the ResEnc L masks.
    - S and N come from ResEnc L itself (N = ResEnc L probabilities).
    - F comes from the same Dataset250 5-fold maps as R4.
    - V comes from the same ViT seeds as R4.
    - Labels come from the same official matching.
    - The feature code is `b1_features.py --base resencl`. Its matching must reproduce R8's official lesion-wise Dice
      (1e-9), or the run aborts.
  - **Model and rule:** the same logistic model, C grid, inner CV and §5 rule. d̂ and m̂ are estimated from the ResEnc L
    components.
    - Patient-grouped 5-fold CV (addendum 03), the same folds as R4.
    - **Only the S+N+F+V set is fit** (§6 defines R9 with S+N+F+V only).
    - The scan-mod-5 sensitivity analysis is not run for R9.
  - **Refit:** on all 204 scans, for the freeze (`refit_all204.json` in `val_resencl/patient/`).
- **Scoring:** R8 and R9 are scored with the same B24 standard and official lesion-wise code as R0–R7.
- **Tests:**
  - Claim 4 is the same paired two-sided Wilcoxon on per-scan lesion-wise Dice, R9 vs R8, per region.
  - The full family of 9 tests (claims 1, 2, 4 × ET/TC/WT) is Holm-adjusted, as §7 specifies.
  - The run-1 p-values for claims 1 and 2 do not change; only the adjusted column is added.

## 4. Code changes (opt-in, run-1 behaviour unchanged)
- `b1_features.py`: added `--base resencl` and `--out`. In the default mode the code path is unchanged; the R8/R9 job
  re-runs the default mode into a separate folder and requires byte-identical `components.csv` and `scans.csv`.
- `b1_verifier.py`: added `--base resencl` (S+N+F+V, R9 decision, patient scheme only). The default mode is unchanged.
- `b1_score.py`: when R8/R9 exist, adds them to the table, adds claim 4 and the Holm-9 column. The run-1 table is kept as
  `b1_val_table_run1.{json,md}`.
- **New:** `b1_resencl_infer.py`, `b1_resencl_val.py`, `b1_resencl_rows.py`, `slurm/b1_resencl_val.sbatch`.
- Hashes: `code_hashes_val_run2.sha256`, checked by the job before it starts.
