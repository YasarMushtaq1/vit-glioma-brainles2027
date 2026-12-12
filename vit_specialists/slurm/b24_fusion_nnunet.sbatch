#!/bin/bash
#SBATCH --job-name=b24_fusion_nnunet
#SBATCH --partition=<PARTITION_GPU>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS_GPU>
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.log
# B24 Stage 2 (addendum 08): nnU-Net primary + ViT base fusion rows, seeds 3/4/5, validation only (204 scans).
#  1. fused masks + checks + standard Dice / HD95 (baselines/b24_fusion_val.py, b16 env)
#  2. official lesion-wise metric per seed row (bratsmetrics env)
#  3. per-seed and mean +- std summary (baselines/b24_fusion_summary.py)
# Idempotent: finished steps are skipped on resubmission. Every step runs under the quota guard (addendum 05).
set -euo pipefail
export PYTHONUNBUFFERED=1
V=$HOME/vit_specialists; B=$V/baselines; R=$V/results/baselines/b24_val
source $B/b24_quota_guard.sh
nvidia-smi -L

done_all=1; for s in 3 4 5; do [ -f $R/fusion_nnunet_vit_seed$s/summary.json ] || done_all=0; done
[ $done_all = 1 ] || (source $V/env.sh >/dev/null; cd $V; guarded python baselines/b24_fusion_val.py --baseline nnunet --workers 24)

for s in 3 4 5; do
  NAME=fusion_nnunet_vit_seed$s
  [ -f $R/$NAME/lesionwise.csv ] && continue
  (cd $V && guarded micromamba run -n bratsmetrics python baselines/b24_lesionwise.py --masks $R/$NAME/masks --out $R/$NAME/lesionwise.csv --workers 24)
done
(cd $V && guarded python3 baselines/b24_fusion_summary.py --baseline nnunet)
echo B24_FUSION_NNUNET_DONE
