# B24 — strong baselines on our split (pre-declared before any full training)

Declared on 2026-12-03, before any full baseline training. Script and file hashes: `b24_predeclaration_hashes.json`.
Our models (B9*, B14, B16, B21, B22, B23) are frozen: no code, checkpoint, result, config or lock file of theirs is changed.
All new work lives in `baselines/` and `results/baselines/`.

## Baselines

| # | Baseline | Code | Status |
|---|---|---|---|
| 1 | nnU-Net v2, `3d_fullres`, region-based BraTS training | `nnunetv2` 2.8.1 (PyPI), env `nnunet` | trained |
| 2 | HybridMamba (Wu et al., MICCAI 2025) | no public code (see below) | **not trained** — not reimplemented from the paper |
| 3 | SegMamba | github.com/ge-xing/SegMamba @ `cff35970e0c542ad940b5701267f1ac888298b06`, env `segmamba` | trained |

HybridMamba: the MICCAI 2025 paper page lists "Link to the Code Repository: N/A" (the authors' rebuttal says "we commit to
open our code"); arXiv 2509.14609 has no code link; the only repository, github.com/victoriawwu/HybridMamba (first author,
created 2025-09-17, last commit `6f78cb304e`), contains a README and two figures, no code; the SegMamba group's GitHub
(ge-xing) has no HybridMamba repository; Papers with Code is discontinued and Hugging Face Papers has no entry.

## Data and split (same for everyone)
- Train = `train.csv` (792 scans), validation = `val.csv` (204 scans), both verified against `split_metadata.json`
  (`results/baselines/b24_split_check.json`). Validation is used for checkpoint selection only.
- Test scans are not in any baseline's training data or preprocessed folders; they are converted only in the one-shot test
  run, in memory or in a temporary folder deleted afterwards.

## Recipes (official, only the split substituted)

**nnU-Net v2.** Raw dataset `Dataset240_BraTS23GLI_oursplit` built from the 996 train+val scans as in nnU-Net's own BraTS
example (`Dataset137_BraTS21.py`): channels T1 (t1n), T1ce (t1c), T2 (t2w), Flair (t2f); labels ED 1, NCR 2, ET 3; regions
whole tumor (1,2,3), tumor core (2,3), enhancing tumor (3), `regions_class_order` (1,2,3). Default planning and
preprocessing, `splits_final.json` with one fold 0 = our train / our val. Default trainer `nnUNetTrainer`, 1000 epochs,
fold 0 only. No seed option in nnU-Net (framework default).

**SegMamba.** Official scripts unchanged: `1_rename_mri_data.py` equivalent (symlinks), `2_preprocessing_mri.py`
(1 mm, z-score, nonzero crop), `3_train.py` (SegMamba 4→4, depths [2,2,2,2], features [48,96,192,384]; CE loss; SGD lr
1e-2, momentum 0.99, Nesterov, wd 3e-5; poly schedule; AMP; batch 2; patch 128³; nnU-Net-style augmentation; 1000 epochs ×
250 steps; validation every 2 epochs on 100 foreground-centred validation patches; `best_model` and `final_model` saved).
Seeds are the framework's hard-coded ones (script 123, `Trainer.train` 42); there is no seed option.

## Checkpoints and rows
| Row | Checkpoint | Inference | Role |
|---|---|---|---|
| nnU-Net | `checkpoint_best.pth` (best on our validation fold by nnU-Net's own EMA pseudo-Dice, official recipe) | default, mirroring TTA on | primary |
| nnU-Net (whole-scan selected) | the saved checkpoint with the best whole-scan validation mean Dice, our evaluator (see below) | default, mirroring on | secondary |
| nnU-Net (no TTA) | `checkpoint_best.pth` | `--disable_tta` | secondary (matches ours: no TTA) |
| nnU-Net (final) | `checkpoint_final.pth` | default, mirroring on | secondary |
| SegMamba | `best_model_*.pt` (best on 100 validation patches, their own routine, official recipe) | official `4_predict.py`: mirroring on 3 axes | primary |
| SegMamba (whole-scan selected) | the saved checkpoint with the best whole-scan validation mean Dice, our evaluator (see below) | mirroring on | secondary |
| SegMamba (no TTA) | `best_model_*.pt` | mirroring off | secondary |
| SegMamba (final) | `final_model_*.pt` | mirroring on | secondary |
| nnU-Net + ViT base | ½ nnU-Net primary + ½ ViT base (no-MAE B21/B23 base, seed 3, 4 or 5) per region | see fusion below | fusion, 3 seeds |
| SegMamba + ViT base | ½ SegMamba primary + ½ ViT base (seed 3, 4 or 5) per region | see fusion below | fusion, 3 seeds |
| Ours | B16; tiers (a), (b), (c) for seeds 3, 4, 5 (frozen) | as recorded (no TTA) | reference |

**Baseline + ViT base fusion (fixed, nothing tuned).** For ET, TC and WT separately: fused probability = ½ baseline +
½ ViT base, threshold 0.5 — the same rule as our tier (b) with the baseline in place of B9*. Baseline member = its primary
row (official checkpoint, default inference with mirroring), as region probabilities in the original grid:
nnU-Net region-based sigmoid outputs (`--save_probabilities`; WT, TC, ET channels); SegMamba softmax over its 4 labels,
converted to regions as ET = p(3), TC = p(1) + p(3), WT = p(1) + p(2) + p(3), un-cropped with the official
`predict_noncrop_probability`. Both are moved into our evaluator space with the same orientation/spacing steps as the
labels (1 mm grid, so spacing is the identity). ViT base member = the frozen no-MAE base, sliding window 128³, overlap 0.5,
Gaussian, bf16, no TTA, exactly as recorded in B21/B23. One fused row per ViT seed (3, 4, 5); reported as mean ± sample std
(ddof 1) over the three seeds, with per-seed values. Same metrics as every other row (standard Dice, HD95, lesion-wise).

**Whole-scan selection (secondary rows; the same protocol as our models).** Saved checkpoints:
- nnU-Net: a copy of every 50-epoch checkpoint (`checkpoint_ep0050` … `checkpoint_ep0950`, kept by
  `baselines/nnunet/b24_nnunet_train.py`; nnU-Net itself overwrites `checkpoint_latest`), plus `checkpoint_final` and
  `checkpoint_best`;
- SegMamba: model weights every 50 epochs (`b24_ckpt_ep0050` … `b24_ckpt_ep1000`), plus their own `best_model` (and
  `final_model`, identical weights to `ep1000`, counted once).
Each candidate is run on all 204 validation scans **without mirroring** (no TTA, as our models), mapped into our evaluator
space and scored with our standard Dice; the candidate with the highest mean of ET/TC/WT Dice is selected; a tie goes to the
later-saved checkpoint. Only the chosen checkpoint is then run with the same inference as the primary row (mirroring on),
and that is the reported secondary row. If it is the official checkpoint, the two rows coincide and both are reported. The
selection uses validation only and happens before the test run; both rows are reported on validation and test.

No post-processing for any row. Each baseline prediction is a BraTS label map in the original 240×240×155 grid
(nnU-Net's own export; SegMamba's official un-crop), mapped into our evaluator space by the exact label branch of our
transform (`Orientationd` RAS + `Spacingd` 1 mm nearest + ET/TC/WT conversion) — the same tensor our ground truth is.

## Metrics (all rows, validation and test)
- **Standard Dice** (primary): project evaluator, per-scan `case_dice`, aggregate over scans with a non-empty reference
  (= `DiceMetric(include_background=True, reduction="mean_batch")`), ET/TC/WT and their mean.
- **HD95** (primary): MONAI `compute_hausdorff_distance(percentile=95)`, mm, on scans with a non-empty reference; an empty
  prediction against a non-empty reference scores 373.13 mm.
- **Lesion-wise Dice and HD95** (official BraTS 2023): rachitsaluja/BraTS-2023-Metrics @
  `43c905242b2eecf421d4ab2da7af8ece9777d322`, `metrics.py`, challenge `BraTS-GLI` (dilation 3, lesion threshold 50 voxels,
  FP/FN penalties as in the code), run unmodified (only the file read is redirected to in-memory region masks; see
  `baselines/b24_lesionwise.py`, checked equal to the file path). All scans, as the official code scores them. Our frozen
  models are rescored with this metric too — a new metric on frozen models, not a model change.
- **Cost**: parameters; inference s/scan on one H100 (model forward incl. TTA where used, excluding data loading and the
  first two scans, as in B23); peak inference GPU memory; training GPU-hours.
- **Reproduction**: our models' standard Dice must match the recorded B23 values within 1e-4 overall and 2e-3 per scan.

## Statistics (test only, pre-declared)
Per-scan two-sided Wilcoxon signed-rank test (`scipy.stats.wilcoxon`, default zero handling), per region (ET, TC, WT),
on standard Dice over scans with a non-empty reference. Seeded rows enter as the per-scan mean over seeds 3, 4, 5.
Three comparison families (baselines = nnU-Net primary, SegMamba primary; fusions = nnU-Net + ViT base, SegMamba + ViT base):
1. **Ours vs baselines**: tier (b) and tier (c), each vs each baseline primary row — 2 × 2 × 3 regions = 12 tests.
2. **Fusion vs its baseline**: each baseline + ViT base fusion vs that baseline's primary row (does adding the ViT base
   help?) — 2 × 3 regions = 6 tests.
3. **Fusion vs ours**: each baseline + ViT base fusion vs our tier (b) and vs our tier (c) — 2 × 2 × 3 regions = 12 tests.
Holm–Bonferroni correction within each family (step-down over that family's p-values, adjusted p = running maximum of
(m − i + 1)·p₍ᵢ₎, capped at 1; implemented directly, α = 0.05). Both raw and Holm-adjusted p-values are reported for
every test, with the direction (median per-scan difference). No other tests.

## Test
One run, after the validation report (STOP 2) and the owner's go-ahead, with the b22_test / B23 safeguards: lock file
before the first test scan is scored; config, rows, metrics and every checkpoint/script hash written before any test scan
is read; 8 validation scans through the test pipeline must match their recorded per-scan values; no score printed until all
255 scans are done; test volumes processed in memory or a temporary folder deleted after the run. Our standard-Dice numbers
must reproduce the recorded B22/B23 test values exactly. Nothing is selected from the test results.

## Recipe deviations known at declaration (infrastructure only; training mathematics unchanged)
nnU-Net
1. Images are symlinked into `imagesTr` (the BraTS example copies them); labels are rewritten with the example's own
   SimpleITK code, with ET read as label 3 (BraTS 2023) instead of 4 (BraTS 2021).
2. `splits_final.json` replaced by one fold 0 = our split (as required by the brief).
3. Training is launched through `b24_nnunet_train.py`, which calls nnU-Net's `run_training` with the default trainer and
   only keeps a copy of each 50-epoch checkpoint (for the whole-scan selection).
4. `nnunetv2` 2.8.1 from PyPI pulled torch 2.15.0+cu132 (GPU driver 610.43 supports it); preprocessing with `-np 32`.

SegMamba
5. The official rename step is reproduced with symlinks (original files untouched).
6. Our split replaces the repo's random 70/10/20 split of all scans (`get_train_val_test_loader_from_train`).
7. Resume: `b24_segmamba_train.py` re-implements `Trainer.train()` with a start epoch and saves a full training checkpoint
   after every validation; after a restart the data-augmentation random stream differs from an uninterrupted run.
8. Model weights also saved every 50 epochs (whole-scan selection candidates); their own saves unchanged.
9. Seeds are the framework's hard-coded 123 / 42 (no seed option; seed 3 not applicable).
10. Environment: torch 2.0.1+cu118, CUDA 11.8 toolkit from conda, repo's own `causal-conv1d` 1.0.0 and `mamba_ssm` 1.0.1
    compiled for sm_90; all packages installed under a torch==2.0.1 constraint.
11. Inference writes the argmax label map un-cropped with the official function (the official script un-crops the derived
    TC/WT/ET channels; same voxels), saved with the scan's geometry; region probabilities are also saved for the fusion rows.

Any further deviation found later (e.g. an epoch cut if SegMamba's 1000 epochs exceed ~3 days on one H100) is recorded in a
dated, separately hashed addendum; this file is not edited after hashing.
