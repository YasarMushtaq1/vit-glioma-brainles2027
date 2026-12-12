# B25/B1 — one-shot test run: pipeline plan (2026-12-06)

Implements pre-declaration §2 ("our 255-scan test split: secondary only; one pre-declared run of all §6 rows, reported as
'previously opened set'") under addendum 04: no official-validation submission, the test run follows the §8 freeze.
Owner's order (2026-12-06): B24 test → R8/R9 + §8 freeze (addendum 05) → B1 test, reusing B24's nnU-Net test predictions.
Written and hashed with the freeze, **before any B1 step reads a test scan**.

## Rows and frozen rules
- R0 nnU-Net primary: B24's test predictions of the same model, reused unchanged. R0 must reproduce B24's nnU-Net row
  scan by scan (1e-9).
- R1 size thresholds and R2 fold filter: rules with no fitted parameter.
- R3 5-fold ensemble: the Dataset250 fold models, final checkpoints, mirroring.
- R4–R7: the verifier models and the d̂/m̂ tables **frozen in addendum 05** (fit on all 204 validation scans,
  patient-grouped inner CV for C).
- R8 ResEnc L: Dataset251 fold 0, `checkpoint_best`, mirroring.
- R9: the frozen ResEnc L verifier (S+N+F+V) and its d̂/m̂ tables.
- Nothing is fit or selected on test. The scan-mod-5 sensitivity rows are validation-only (cross-validation variants).

## Code
- `b25/b1_test.py` (orchestrator) imports the validated B1 functions unchanged:
  - `b1_fold_stream.add_fold` and `finalize`;
  - `b1_fold_stream.probabilities`;
  - `b1_features.analyse`;
  - `b1_verifier.rule`, `size_bin` and the feature sets;
  - `b24_fusion_val._score` and `nnunet_probabilities`;
  - the B23 ViT loaders.

  Only the folder constants and the scan list change. The frozen logistic models are applied from their stored
  coefficients: q = σ(((x − mean) / scale) · coef + intercept).
- `b25/b1_test_infer.py`: the predictor settings of `b1_fold_infer.py` and `b1_resencl_infer.py`, with input from a
  records file.

## Order and safeguards (`slurm/b1_test.sbatch`)
**Part A** uses the 8 B24 check scans (validation) and reads no test scan:
1. `setup`: refuses if the lock exists or the B24 test has not completed; writes `config.json` with the SHA-256 of
   every script, this plan, addendum 05 and both frozen model files.
2. The full pipeline on the 8 scans. It must reproduce the stored validation intermediates exactly:
   - the 5 fold masks (equal) and the fold mean (≤ 1e-3);
   - the ResEnc L masks (equal);
   - the cache entries: truth, nnU-Net masks and probabilities, ViT seed masks (equal);
   - every feature of every component, for both bases (≤ 1e-6), with the same component count;
   - R0 vs B24 (≤ 1e-9);
   - the feature matching vs the official lesion-wise Dice of R0 and R8 (≤ 1e-9).

**Part B** (`lock` first; refuses unless Part A passed and no hashed file changed):
1. The same pipeline on the 255 test scans. Fold maps and ResEnc L are streamed. The probability caches are built in
   chunks of 32 scans and deleted right after their features.
2. Frozen decisions, then rows, standard and official lesion-wise scores, and the checks above.
3. `report`: all rows; claims 1, 2 and 4 by Wilcoxon with Holm over 9; claim 3. Reported as secondary to validation,
   on a previously opened set.

No score is printed before `report`.

**If the job fails after the lock,** resuming requires the owner's decision (`B1_RESUME=1`) and an addendum.

**After the run,** B24's nnU-Net test predictions (`baselines/b24_test_tmp/test/nnunet_primary`) are deleted.
