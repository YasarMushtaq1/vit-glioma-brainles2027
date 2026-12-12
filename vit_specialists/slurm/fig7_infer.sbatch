#!/bin/bash
#SBATCH --job-name=fig7_infer
#SBATCH --partition=<PARTITION_GPU>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS_GPU>
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.log
# Paper Fig. 7: validation-only inference on 3 scans chosen by a fixed rule (owner-approved 2026-12-04). Quota guard on.
set -euo pipefail
V=$HOME/vit_specialists
source $V/baselines/b24_quota_guard.sh
source $V/env.sh >/dev/null
cd $V
guarded python paper/scripts/fig7_infer.py
