#!/bin/bash
#SBATCH --job-name=b24_segmamba
#SBATCH --partition=<PARTITION_GPU>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS_GPU>
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.log
# B24 Stage 1: SegMamba full training, official recipe (1000 epochs x 250 steps), our split, run run_001.
# Resumable: b24_segmamba_train.py restores runs/run_001/latest_checkpoint.pt if present (saved after every validation).
# Resubmit the same file to resume. Quota guard (addendum 05) stops the run if free quota < 20 GiB.
set -euo pipefail
export PYTHONUNBUFFERED=1
B=$HOME/vit_specialists/baselines
source $B/segmamba/segmamba_env.sh
source $B/b24_quota_guard.sh
nvidia-smi -L
guarded python $B/segmamba/b24_segmamba_train.py --run run_001
echo SEGMAMBA_TRAINING_DONE
