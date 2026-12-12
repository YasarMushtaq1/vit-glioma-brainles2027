# B24 addendum 03 — second interruption and launcher fixes (2026-12-03)

Jobs 60205 (nnU-Net resume) and 60206 (SegMamba Stage 0 rerun), both on node g003, failed:
- 60206 at 11:18:34, exit 13, after the official preprocessing had completed (996 `.npz` written, `.preprocessed` set). Cause:
  a launcher bug — `ls ... | head -4` under `set -o pipefail`; `head` closes the pipe, `ls` dies of SIGPIPE (13). Not a
  SegMamba or data problem.
- 60205 at 11:16:57, exit 120 (Python could not flush stdout at exit), after 388 epochs started; last checkpoint
  `checkpoint_latest` = 350 epochs completed (`checkpoint_ep0350.pth` kept). No traceback was kept because stdout was buffered.
  Both nnU-Net failures (60038 at 02:32, 60205 at 11:16) happened while SegMamba's official preprocessing was writing its
  output on the same node; the cause is not established.

Changes (launchers only; no training, model, data or evaluation code changed):
- `slurm/b24_segmamba_stage0.sbatch`: the `ls | head` line replaced by a `find | wc -l` count.
- `slurm/b24_nnunet_train.sbatch`: `PYTHONUNBUFFERED=1`, so console output and any traceback are kept.
- The two jobs are run on different nodes (`--exclude` at submission).
nnU-Net resumes again with its own `--c` from `checkpoint_latest` (epochs 350-387 are repeated; augmentation random stream
differs from an uninterrupted run, as in addendum 02).
