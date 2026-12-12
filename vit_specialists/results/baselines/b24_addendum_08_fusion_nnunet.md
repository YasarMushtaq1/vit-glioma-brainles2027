# B24 addendum 08 — nnU-Net + ViT base fusion code, hashed before any fusion scoring (2026-12-03)

Owner's OK (2026-12-03): go ahead with addendum 08; prioritise the nnU-Net + ViT base fusion rows on validation (seeds
3/4/5) and run them now, since they do not need SegMamba. Validation only (the 204 scans of
`baselines/splits/val_ids.txt`); no test scan is read; every step runs under the quota guard (addendum 05).

Rule (unchanged from the pre-declaration, "Baseline + ViT base fusion"): for ET, TC and WT separately, fused = ½ nnU-Net
primary + ½ ViT base (frozen no-MAE base, seed 3, 4 or 5), mask = fused ≥ 0.5. Nothing is tuned. One row per seed;
mean ± sample std (ddof 1) over the seeds, with per-seed values.

Files (hashes in `b24_addendum_08_hashes.json`):
- `baselines/b24_fusion_val.py` — members:
  - nnU-Net: the saved region sigmoid maps of the `nnunet_primary` row (checkpoint_best, mirroring; addendum 07),
    channels WT, TC, ET in SimpleITK array order (z, y, x) on the original grid. Reordered to ET, TC, WT and (x, y, z),
    given the affine of the scan's exported NIfTI as read by MONAI `LoadImage` (the reader of our label branch), then
    `Orientation("RAS")` and `Spacing(1 mm, bilinear)`, the label branch's spatial steps (spacing is the identity).
  - ViT base: loaded and run with `load_vit` / `vit_probabilities` imported unchanged from
    `experiments/evaluate_b23_tiers.py` and `src/proposed/vit_seg_training.py` (sliding window 128³, overlap 0.5,
    Gaussian, bf16, no TTA), on the cached validation volumes, as in B23.

  Checks, abort on the first failure:
  1. **Truth.** Each scan's cached label hashes to its `truth_check.json` hash.
  2. **Geometry.** The nnU-Net probabilities, once moved into our space and decoded with nnU-Net's own region rule
     (WT, TC, ET > 0.5, later regions overwriting), must give exactly the `nnunet_primary` masks: 0 voxels may differ on
     every scan.
  3. **ViT.** Each seed's base alone matches its recorded per-scan Dice (2e-3) and its recorded B23 tier (a) Dice
     (1e-4).

  Outputs:
  - `results/baselines/b24_val/fusion_nnunet_vit_seed{3,4,5}/` holds `per_scan.csv`, `summary.json` (standard Dice and
    HD95, scored with `b24_metrics.py` exactly as in `b24_score_val.py`), and `masks/` for the lesion-wise metric.
  - `results/baselines/b24_val/fusion_nnunet_checks.json`.
- `baselines/b24_fusion_summary.py` — per-seed values and mean ± std, including lesion-wise Dice/HD95 (the mean over
  the 204 scans of the official per-scan values).
  - Cost = nnU-Net primary (parameters, s/scan from its `timing.json`) + ViT base (parameters, s/scan recorded in B23).
  - Writes `results/baselines/b24_val/fusion_nnunet_vit.json`.
- `slurm/b24_fusion_nnunet.sbatch` — runs the fusion and scoring, then the official lesion-wise metric per seed row
  (`b24_lesionwise.py`, unchanged), then the summary. It skips finished steps.

Unchanged and reused (hashes recorded for reference):
- `baselines/b24_metrics.py`, `baselines/b24_lesionwise.py` — as in the pre-declaration.
- `experiments/evaluate_b23_tiers.py`, `src/proposed/vit_seg_training.py` — B23, read-only.

Not in this addendum (a later addendum, before they run):
- SegMamba Stage 2 (selection, rows, probabilities).
- The SegMamba + ViT base fusion rows.
- The rescoring of our frozen models with HD95 and lesion-wise, with the reproduction checks.
