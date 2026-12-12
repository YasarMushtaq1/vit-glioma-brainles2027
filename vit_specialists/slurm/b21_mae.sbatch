#!/bin/bash
#SBATCH --job-name=b21_mae
#SBATCH --partition=<PARTITION_GPU>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS_GPU>
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=48
#SBATCH --mem=192G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.log
# B21 MAE pretraining. Resumable: submit again (or chain with --dependency=afterany) to continue.
# The 400-epoch cosine horizon fits inside the 24 h cap at the measured ~2-3 min/epoch.
set -euo pipefail
source ~/vit_specialists/env.sh
nvidia-smi -L
python -W ignore experiments/train_b21_mae.py --epochs 400 --job-hours 11.5 --workers 40
