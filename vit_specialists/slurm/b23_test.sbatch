#!/bin/bash
#SBATCH --job-name=b23_test
#SBATCH --partition=<PARTITION_GPU>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS_GPU>
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.log
# ONE-SHOT pre-declared test evaluation (B23 tiers, seeds 3-5, B16 reference). Refuses to run a second time.
set -euo pipefail
source ~/vit_specialists/env.sh
nvidia-smi -L
python -W ignore experiments/evaluate_b23_test.py
