# B24 one-shot test: pipeline plan (2026-12-06)

Written and hashed **before any test scan is read**. It implements the "Test" section of `b24_predeclaration.md`. The
owner authorised the run on 2026-12-06, after the STOP 2 validation table (`b24_val/stop2_validation_table.md`).
Nothing in the pre-declared rows, metrics or tests changes. This file states how they are run.

## Rows (255 test scans)
- **nnU-Net primary:** Dataset240, fold 0, `checkpoint_best`, mirroring. The whole-scan selected row is the same model
  (validation selection chose `checkpoint_best`), so it is reported once and marked as identical.
- **SegMamba primary** (official `best_model`, mirroring) and **SegMamba whole-scan selected** (epoch 1000, mirroring).
- **nnU-Net + ViT** and **SegMamba + ViT:** per region, ½ baseline probability + ½ ViT base, then ≥ 0.5. One row per
  ViT seed 3, 4, 5.
- **Our frozen models, rescored:** B16, and tiers (a), (b), (c) for seeds 3, 4, 5, built exactly as in B23.
- **Not run on test:** the extra reference rows that exist on validation only (final checkpoint, no mirroring). They are
  not pre-declared test rows.

## Code (no validated function is changed)
- **`baselines/b24_test.py`** (b16 env, orchestrator). It imports these validated functions unchanged:
  - `b24_score_val.prediction`: label maps into our space;
  - `b24_fusion_val.nnunet_probabilities` / `nnunet_decoded`;
  - `b24_fusion_val_segmamba.segmamba_member`: SegMamba region probabilities, label-map decoding and the addendum-11
    float16-tie check;
  - `evaluate_b23_tiers` and `cnn_members`: ViT, B9*, B14 and the tiers;
  - `b24_fusion_val._score` and `b24_metrics.aggregate`: Dice and HD95.

  The only differences from validation are the prediction folders (the modules' folder constants are pointed at this
  run's folders) and the scan list.
- **`baselines/nnunet/b24_test_nnunet.py`** (nnunet env): the primary-row predictor settings of `b24_nnunet_predict.py`,
  with an input folder of symlinks built from a records file.
- **`baselines/segmamba/b24_test_segmamba.py`** (segmamba env):
  - preprocessing: the official step-1 layout (symlinks) plus the official `MultiModalityPreprocessor.run`, with the
    arguments of the official `2_preprocessing_mri.py`. Normalisation is per scan. The official `plan()` step only
    computes statistics that `run()` does not use, so it is not called.
  - inference: the code of `b24_segmamba_stage2.py`, imported.
- **Lesion-wise metric:** `baselines/b24_lesionwise.py` (bratsmetrics env), unchanged.

## Order and safeguards (`slurm/b24_test.sbatch`)
**Part A** reads no test scan:
1. `setup`:
   - refuses to run if the lock exists;
   - checks that the test manifest holds 255 scans, disjoint from train and validation;
   - writes `results/baselines/b24_test/config.json` with the SHA-256 of every checkpoint (nnU-Net, both SegMamba,
     B9*, B14, and the 12 ViT models), every script and this plan.
2. **Pipeline check:** the first 8 validation scans go through the exact test pipeline (nnU-Net and SegMamba inference,
   SegMamba preprocessing, every row). Each row's per-scan Dice must be within 2e-3 of its recorded B24 validation value.

**Part B** is submitted on hold and released only after the owner has seen this plan:
1. `lock`: refuses unless the pipeline check passed and every script hash still equals `config.json`. Then it creates
   `attempt.lock` (O_EXCL); the one attempt starts here.
2. nnU-Net test inference. SegMamba test preprocessing and inference run in chunks of 64 scans (quota), and each
   temporary chunk is deleted after it is used.
3. `members --set test`. Per scan:
   - the ground truth equals the label branch;
   - the nnU-Net probabilities decode to its exported masks (0 voxels differ);
   - the SegMamba label-map decoding equals its scored masks;
   - float16 ties are recorded (addendum 11);
   - the CNN hashes are unchanged before and after.
4. `score --set test`: our rows must reproduce B22/B23 test per scan (2e-3) and overall (1e-4), or the run stops.
5. The official lesion-wise metric for every row.
6. `report`: the tables and the three pre-declared Wilcoxon families with Holm correction. **No score is printed
   before this step.**

**Kept:**
- nnU-Net's test predictions (label maps and probabilities) stay in `baselines/b24_test_tmp/test/nnunet_primary`,
  because the pre-declared B1 test reuses them. They are deleted after the B1 test.
- SegMamba's test predictions and preprocessed volumes are deleted after step 3.
- Test images are never copied.

**If the job fails after the lock,** it is not restarted without the owner's decision. Resuming requires
`B24_RESUME=1`, and the failure is recorded in an addendum.

## Statistics (as pre-declared)
- Per-scan two-sided Wilcoxon on standard Dice, per region, over scans with a non-empty reference. Seeded rows enter as
  the per-scan mean over seeds.
- **Family 1:** tiers (b) and (c) vs nnU-Net primary and SegMamba primary (12 tests).
- **Family 2:** each fusion vs its baseline (6 tests).
- **Family 3:** each fusion vs tiers (b) and (c) (12 tests).
- Holm correction within each family. Raw and adjusted p-values are reported, with the median difference.
