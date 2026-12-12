#!/bin/bash
#SBATCH --job-name=b21_stage0
#SBATCH --partition=<PARTITION_GPU>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS_GPU>
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.log
# Stage 0: unit tests (new + existing B16) and the B21 benchmark. Submit from ~/vit_specialists/slurm.
set -euo pipefail
source ~/vit_specialists/env.sh
nvidia-smi -L
echo "== B21 tests"; python -m pytest -q tests/test_b21_vit3d.py
echo "== B16 tests (champion repo, read-only)"; (cd ~/b16_champion && PYTHONPATH=~/b16_champion python -m pytest -q tests/test_b16_probability_ensemble.py)
echo "== benchmark"; python experiments/benchmark_b21_vit3d.py --workers 15
