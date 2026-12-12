#!/bin/bash
#SBATCH --job-name=b1_folds_val
#SBATCH --partition=<PARTITION_GPU>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS_GPU>
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x_%j.log
# B25/B1 §3.2 + addendum 02: Dataset250 fold models 0-4 on the 204 validation scans, streamed (one fold at a time: predict,
# add to the per-scan accumulators, delete the fold's maps), then finalize (mean, std, 5 fold masks). Validation only.
# Idempotent: a fold already in every accumulator is skipped; each step runs under the quota guard.
set -euo pipefail
export PYTHONUNBUFFERED=1
V=$HOME/vit_specialists; TMP=$V/baselines/nnunet/val_predictions/b1_fold_tmp
source $V/baselines/b24_quota_guard.sh
nvidia-smi -L
mkdir -p $V/results/b25_b1/fold_timing
for F in 0 1 2 3 4; do
  if (source $V/env.sh >/dev/null; cd $V; python3 - "$F" <<'E'
import sys, numpy as np, pathlib
f = int(sys.argv[1]); d = pathlib.Path("results/b25_b1/folds_val")
ids = pathlib.Path("baselines/splits/val_ids.txt").read_text().split()
ok = all((d / f"{c}.npz").exists() and f in list(np.load(d / f"{c}.npz")["folds"]) for c in ids)
sys.exit(0 if ok else 1)
E
  ); then echo "fold $F already streamed"; continue; fi
  rm -rf $TMP
  (source $V/baselines/nnunet/nnunet_env.sh >/dev/null; cd $V; guarded python b25/b1_fold_infer.py --fold $F --out $TMP)
  cp $TMP/timing.json $V/results/b25_b1/fold_timing/fold_$F.json
  (source $V/env.sh >/dev/null; cd $V; guarded python b25/b1_fold_stream.py --fold $F --pred $TMP)
  rm -rf $TMP
done
(source $V/env.sh >/dev/null; cd $V; guarded python b25/b1_fold_stream.py --finalize)
du -sh $V/results/b25_b1/folds_val
echo B1_FOLDS_VAL_DONE
