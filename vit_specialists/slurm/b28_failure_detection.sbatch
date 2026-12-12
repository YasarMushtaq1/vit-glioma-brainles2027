#!/bin/bash
#SBATCH --job-name=b28_failure_detection
#SBATCH --partition=<PARTITION_GPU>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS_GPU>
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.log
# B28 (pre-declared, results/b28_failure_detection/predeclaration.md): scan-level failure detection on validation, CPU
# only (no GPU requested). Reads the B25 cache and the B1 fold masks; no test scan is read. Under the quota guard.
set -euo pipefail
export PYTHONUNBUFFERED=1
V=$HOME/vit_specialists
source $V/baselines/b24_quota_guard.sh
(cd $V && sha256sum -c results/b28_failure_detection/code_hashes.sha256)
(source $V/env.sh >/dev/null; cd $V; guarded python b28/b28_failure_detection.py --workers 16 --resamples 10000)
