#!/bin/bash
#SBATCH --job-name=b25_analyze
#SBATCH --partition=<PARTITION_GPU>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS_GPU>
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.log
# B25 Part A step 2: CPU error analysis of nnU-Net on validation (bratsmetrics env). No training. Quota guard on.
set -euo pipefail
export PYTHONUNBUFFERED=1
V=$HOME/vit_specialists
source $V/baselines/b24_quota_guard.sh
cd $V
guarded micromamba run -n bratsmetrics python b25/b25_analyze.py --workers 30
echo B25_ANALYZE_DONE
