# B25/B1 addendum 01 — datasets, splits and job order (2026-12-04)

**What was done (job 60626, 8 min, exit 0).**
- Built Dataset250 (792 training scans) and Dataset251 (996 cases, ResEnc L) with `b25/b1_datasets.py` and
  `slurm/b1_prep.sbatch`.
- Dataset240 was only read. All files and links are new.
- **Dataset250 plans:** made from the 792 training scans alone. 3d_fullres, patch 128³, batch 2, PlainConvUNet; the same
  architecture settings as Dataset240.
- **Dataset250 folds:** patient-grouped. Train/val sizes 631/161, 635/157, 631/161, 634/158 and 637/155 scans. No
  patient is in two folds (checked by the script).
- **Dataset251 plans:** `nnUNetResEncUNetLPlans`, 3d_fullres, patch 160×192×160, batch 3, ResidualEncoderUNet, blocks
  (1, 3, 4, 6, 6, 6).
- **Dataset251 splits:** a copy of Dataset240's (fold 0 = our split).
- Preprocessed sizes: 13 GiB (Dataset250) and 17 GiB (Dataset251).

**Deviation, recorded honestly.** The pre-declaration (§3.2) says the Dataset250 split file is hashed before training.
- The file was written by the prep job, and fold 0 (job 60627) started automatically when that job ended.
- The hash below was computed a few minutes after fold 0 started.
- The file is deterministic (sorted patient IDs, patient i → fold i mod 5) and was not changed after it was written.
  This can be re-checked by regenerating it with `b1_datasets.py splits`.

**Job order.** Folds 1–4 and ResEnc L (jobs 60628–60632) were put on hold so that the B24 jobs (Fig. 7 inference,
rescoring of our models, SegMamba Stage 2) could use the 2-GPU allowance first. They are released automatically: fold 0
is already running, and the rest follow once SegMamba Stage 2 starts. Nothing about the training changes.
