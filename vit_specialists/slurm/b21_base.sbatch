#!/bin/bash
#SBATCH --job-name=b21_base
#SBATCH --partition=<PARTITION_GPU>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS_GPU>
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=23:30:00
#SBATCH --output=logs/%x_%j.log
# B21 stage 2 (ViT base model). usage: sbatch b21_base.sbatch [--no-mae]     (train, then finalize: per-case metrics + B9* correlation)
# Resumable: exit code 3 means the job budget ran out; submit again to continue.
set -euo pipefail
source ~/vit_specialists/env.sh
nvidia-smi -L
python -W ignore experiments/train_b21_vit_base.py train "$@" --job-hours 23
python -W ignore experiments/train_b21_vit_base.py finalize "$@"
