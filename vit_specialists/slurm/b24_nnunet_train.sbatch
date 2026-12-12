#!/bin/bash
#SBATCH --job-name=b24_nnunet
#SBATCH --partition=<PARTITION_GPU>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS_GPU>
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.log
# B24 Stage 1: nnU-Net v2 full training, 3d_fullres, fold 0 = our split, default trainer, 1000 epochs.
# Resumable: --c continues from checkpoint_latest (nnU-Net starts fresh if none exists). Resubmit the same file to resume.
set -euo pipefail
export PYTHONUNBUFFERED=1  # addendum 03: keep console output (and any traceback) if the job dies
source $HOME/vit_specialists/baselines/nnunet/nnunet_env.sh
nvidia-smi -L
source $HOME/vit_specialists/baselines/b24_quota_guard.sh  # addendum 05: stop if free quota < 20 GiB
guarded python $B24/nnunet/b24_nnunet_train.py --c
echo NNUNET_TRAINING_DONE
