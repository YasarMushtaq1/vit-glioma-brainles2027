#!/bin/bash
#SBATCH --job-name=b1_train
#SBATCH --partition=<PARTITION_GPU>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS_GPU>
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.log
# B25/B1 training (pre-declaration §3): sbatch b1_train.sbatch DATASET_ID FOLD PLANS
#   folds of Dataset250 (nnUNetPlans) or fold 0 of Dataset251 (nnUNetResEncUNetLPlans). Official nnU-Net trainer,
#   3d_fullres, 1000 epochs. Resumable: resubmit the same command (--c continues from checkpoint_latest).
set -euo pipefail
export PYTHONUNBUFFERED=1
D=$1 F=$2 P=$3
V=$HOME/vit_specialists
source $V/baselines/b24_quota_guard.sh
source $V/baselines/nnunet/nnunet_env.sh >/dev/null
nvidia-smi -L
guarded nnUNetv2_train $D 3d_fullres $F -p $P --c
echo B1_TRAIN_DONE $D $F $P
