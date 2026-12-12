# B24 addendum 05 — space recovery, quota guard, checkpoint check (2026-12-03)

Approved by the owner on 2026-12-03 (after addendum 04): delete the four B21 MEN/PED volume caches and `~/.cache/pip`;
keep the GLI caches (`data/cache/gli_train`, `gli_val`) and `data/external`.

## Manifest of the deleted caches (written before deletion; full record `b24_cache_manifest.json`)
Caches built by `experiments/cache_b21_volumes.py` from the sorted case folders in `data/external/<set>` (kept); used only by
B21 MAE pretraining. Each cache's own case list `<set>_shard0of1.json` is kept.

| Folder (`data/cache/`) | GiB | Files | Cases | SHA-256 of sorted case IDs | shard JSON SHA-256 | equals `data/external` cases |
|---|---|---|---|---|---|---|
| `MEN_train` | 133.04 | 1000 | 1000 | `63720e57170ac492138c4b74628bf32a922461a347b707979d6050fb694e1b56` | `4a5068abed1136f4…` | True |
| `MEN_val` | 18.76 | 141 | 141 | `a3b5254a1af254773fe5cf84c6a910bf64143e17bd534d68c7b794bc855e5167` | `63262aad8095df5b…` | True |
| `PED_train` | 13.17 | 99 | 99 | `5d0ab6f3d1a512d6ec589e088e25b53fdb139791d41763a071fe715720bafe9c` | `9b3a1e55ad77ba89…` | True |
| `PED_val` | 5.99 | 45 | 45 | `bdcf8d5883968d1507de3c1a8f27525329f8ebe4ade0d10282494c202c1041c9` | `d6ce4e9d72adaacc…` | True |

B21 MAE case list (`gli_train` + the four sets, 2077 scans, computed as in `experiments/train_b21_mae.py`):
recomputed from the caches `429040515390a557c42fbdf3d11b1a6c9d52c026e7724a6aece59eb229c37837`, equal to the value recorded in
`results/proposed_method/b21_mae/run_001/config.json`, `results/proposed_method/b21_mae/run_001/provenance.json`: True.
The caches can be rebuilt with `slurm/cache_external.sbatch`. No B21 result, checkpoint or config is touched.

Also deleted: `~/.cache/pip` (pip download cache) and all SegMamba preprocessed output
(`baselines/segmamba/work/data/fullres`, incl. the 623 truncated files, and the `.preprocessed` flag); SegMamba's official
preprocessing is redone from scratch in the next Stage 0 job.

## Quota guard
`baselines/b24_quota_guard.sh`: free quota = BeeGFS per-user hard limit − used (`beegfs-ctl --getquota`). Each guarded step
aborts before starting if free quota < 20 GiB (or cannot be read), and is stopped (TERM, then KILL; exit 97) if it drops
below 20 GiB while running (checked every 20 s). Used by every Python step of `slurm/b24_segmamba_stage0.sbatch`, by
`slurm/b24_nnunet_train.sbatch` for any resubmission, and by all later B24 jobs (SegMamba training, Stage 2 inference).
Owner's decision: the running nnU-Net job 60355 was not restarted to add the guard.

## nnU-Net training finished
Job 60355 completed at 16:52 HPC time (`NNUNET_TRAINING_DONE`): 1000 epochs, `checkpoint_final`, `checkpoint_best`,
copies `checkpoint_ep0050` … `checkpoint_ep0950`, nnU-Net's own validation (204 scans). Free quota at the end: 1.79 GiB, so
every saved checkpoint is load-checked with `baselines/nnunet/b24_check_checkpoints.py` (result in `b24_checkpoint_check.txt`).
nnU-Net's own validation output (written under low quota) is not used for any B24 number; Stage 2 re-runs inference.
