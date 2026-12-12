#!/bin/bash
#SBATCH --job-name=b26_nesting
#SBATCH --partition=<PARTITION_GPU>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS_GPU>
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.log
# B26 read-only diagnostic of label-map nesting on validation (CPU work). Quota guard on.
set -euo pipefail
V=$HOME/vit_specialists
source $V/baselines/b24_quota_guard.sh
source $V/env.sh >/dev/null
cd $V
guarded python b26/b26_nesting_diagnostic.py
