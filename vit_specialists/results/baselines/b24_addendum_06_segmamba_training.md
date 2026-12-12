# B24 addendum 06 — SegMamba full training started (2026-12-03)

Owner's OK at STOP 1 (2026-12-03): start SegMamba full training.
Job file `slurm/b24_segmamba_train.sbatch` (hash in `b24_addendum_06_hashes.json`): official recipe via
`baselines/segmamba/b24_segmamba_train.py --run run_001` (1000 epochs x 250 steps, validation every 2 epochs on 100
patches, best_model/final_model, plus b24_ckpt_ep0050 … ep1000), 1 H100, 32 CPUs, 160 GB, 2-day limit, resumable from
runs/run_001/latest_checkpoint.pt by resubmitting the same file, `PYTHONUNBUFFERED=1`, quota guard (addendum 05).
Stage 0 measured 90.8 s per 250-step epoch (+ validation), i.e. ~26-33 GPU-hours; no epoch cut.
Training scripts unchanged since the pre-declaration hashes (b24_segmamba_train.py, segmamba_env.sh).
