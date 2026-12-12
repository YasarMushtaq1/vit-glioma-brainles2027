#!/bin/bash
#SBATCH --job-name=b25_feasibility
#SBATCH --partition=<PARTITION_GPU>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS_GPU>
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.log
# B25 Part B feasibility: CV component-removal rules on nnU-Net validation predictions (CPU, no training). Quota guard on.
set -euo pipefail
export PYTHONUNBUFFERED=1
V=$HOME/vit_specialists
source $V/baselines/b24_quota_guard.sh
cd $V
guarded micromamba run -n bratsmetrics python b25/b25_feasibility.py --workers 30
echo B25_FEASIBILITY_DONE
