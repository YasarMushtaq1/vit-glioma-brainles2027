# B24 addendum 07 — Stage 2 code for nnU-Net, hashed before any validation scoring (2026-12-03)

Owner's OK (2026-12-03): write the Stage 2 code, hash it before running anything, then run nnU-Net's whole-scan selection
and validation inference on the free GPU. Validation only (the 204 scans of `baselines/splits/val_ids.txt`); no test scan
is read; every Python step runs under the quota guard (addendum 05).

Files (hashes in `b24_addendum_07_hashes.json`):
- `baselines/nnunet/b24_nnunet_predict.py` — nnU-Net's own nnUNetPredictor.predict_from_files with the CLI defaults
  (tile step 0.5, Gaussian, mirroring unless `--disable-tta`, `--save-probabilities` for the fusion member); input =
  symlinks to validation scans only; timing of the sliding-window forward (incl. mirroring), first two scans excluded.
- `baselines/b24_score_val.py` — our evaluator: ground truth from the label branch, checked equal to
  `labelled_transform()` on all 204 validation scans (`--truth-check`, hashed per scan and re-verified on every run);
  nnU-Net labels (ED 1, NCR 2, ET 3) -> BraTS labels -> the same label branch; standard Dice and HD95 as pre-declared;
  packed masks for the official lesion-wise metric.
- `baselines/b24_select.py` — the pre-declared selection rule (max mean ET/TC/WT standard Dice, no mirroring; tie -> later
  saved checkpoint).
- `slurm/b24_stage2_nnunet.sbatch` — truth check; selection over 21 candidates in save order (checkpoint_ep0050 …
  ep0950 = epochs 50…950, checkpoint_best = saved at epoch 985, checkpoint_final = 1000; saved epochs from
  `b24_checkpoint_check.txt`); selection predictions deleted after scoring; reported validation rows nnunet_primary
  (checkpoint_best, mirroring, probabilities saved), nnunet_notta (checkpoint_best, no mirroring), nnunet_final
  (checkpoint_final, mirroring), nnunet_selected (chosen checkpoint, mirroring; coincides with primary if the choice is
  checkpoint_best); official lesion-wise metric on the reported rows.
Unchanged and reused: `baselines/b24_metrics.py`, `baselines/b24_lesionwise.py` (pre-declaration hashes).
Not in this addendum (a later addendum, before they run): SegMamba Stage 2, the fusion rows, rescoring of our frozen models.
