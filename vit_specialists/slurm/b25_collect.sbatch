#!/bin/bash
#SBATCH --job-name=b25_collect
#SBATCH --partition=<PARTITION_GPU>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS_GPU>
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.log
# B25 Part A step 1: per-scan maps for the nnU-Net diagnosis (validation only, no training). Quota guard on.
set -euo pipefail
export PYTHONUNBUFFERED=1
V=$HOME/vit_specialists
source $V/baselines/b24_quota_guard.sh
source $V/env.sh >/dev/null
cd $V
nvidia-smi -L
guarded python b25/b25_collect.py
echo B25_COLLECT_DONE
