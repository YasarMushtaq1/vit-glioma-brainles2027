#!/bin/bash
#SBATCH --job-name=b24_rescore_ours
#SBATCH --partition=<PARTITION_GPU>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS_GPU>
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.log
# B24 Stage 2 (addendum 09): rescore our frozen models on validation (HD95, official lesion-wise) with the
# pre-declared reproduction checks. Validation only. Quota guard on every step.
set -euo pipefail
export PYTHONUNBUFFERED=1
V=$HOME/vit_specialists; R=$V/results/baselines/b24_val
source $V/baselines/b24_quota_guard.sh
nvidia-smi -L
(source $V/env.sh >/dev/null; cd $V; guarded python baselines/b24_rescore_ours.py --workers 24)
for d in $R/ours_*/; do
  NAME=$(basename $d)
  [ -f $R/$NAME/lesionwise.csv ] && continue
  (cd $V && guarded micromamba run -n bratsmetrics python baselines/b24_lesionwise.py --masks $R/$NAME/masks --out $R/$NAME/lesionwise.csv --workers 24)
done
echo B24_RESCORE_OURS_DONE
