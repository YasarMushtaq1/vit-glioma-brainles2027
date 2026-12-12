#!/bin/bash
#SBATCH --job-name=b23_tiers
#SBATCH --partition=<PARTITION_GPU>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS_GPU>
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.log
# B23 validation: tiers (a), (b), (c) for seeds 3, 4, 5. Validation only.
set -euo pipefail
source ~/vit_specialists/env.sh
nvidia-smi -L
python -W ignore experiments/evaluate_b23_tiers.py
