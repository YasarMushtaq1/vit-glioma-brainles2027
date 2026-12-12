#!/bin/bash
#SBATCH --job-name=b22_fusion
#SBATCH --partition=<PARTITION_GPU>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS_GPU>
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.log
# B22 fixed-weight ViT + CNN fusion (inference only). usage: sbatch b22_fusion.sbatch --base nomae|mae
# Labels each specialist and the fusion with the current state of the base-selection rule.
set -euo pipefail
source ~/vit_specialists/env.sh
nvidia-smi -L
BASE="${2:-nomae}"
for REGION in ET TC WT; do python -W ignore experiments/train_b21_vit_specialist.py relabel --region "$REGION" --base "$BASE"; done
python -W ignore experiments/evaluate_b22_vit_cnn_fusion.py "$@"
