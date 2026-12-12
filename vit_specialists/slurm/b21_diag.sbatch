#!/bin/bash
#SBATCH --job-name=b21_diag
#SBATCH --partition=<PARTITION_GPU>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS_GPU>
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.log
# DIAGNOSTIC ONLY fusion preview (fixed weights), then rewrite the stage-2 report with the corrected correlation.
set -euo pipefail
source ~/vit_specialists/env.sh
python -W ignore experiments/diagnose_b21_fusion.py
python -W ignore experiments/train_b21_vit_base.py finalize --no-mae
