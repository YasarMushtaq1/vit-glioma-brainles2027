#!/bin/bash
#SBATCH --job-name=b21_spec
#SBATCH --partition=<PARTITION_GPU>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS_GPU>
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.log
# B21 stage 3. usage: sbatch b21_spec.sbatch --region ET --base nomae
set -euo pipefail
source ~/vit_specialists/env.sh
nvidia-smi -L
python -W ignore experiments/train_b21_vit_specialist.py train "$@" --job-hours 5.5
python -W ignore experiments/train_b21_vit_specialist.py finalize "$@"
