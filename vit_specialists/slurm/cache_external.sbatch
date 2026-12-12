#!/bin/bash
#SBATCH --job-name=b21_cache_ext
#SBATCH --partition=<PARTITION_GPU>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS_GPU>
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.log
# Caches MEN/PED images for MAE. Runs on an H100 node only because ZEN4 queues were hours long;
# it uses CPUs only (~10 min). Fails the chain if any case errors.
set -euo pipefail
source ~/vit_specialists/env.sh
python experiments/cache_b21_volumes.py MEN_train MEN_val PED_train PED_val --workers 30
python - <<'PY'
import json, glob, sys
bad = [r for f in glob.glob("data/cache/*_shard0of1.json") for r in json.load(open(f)) if r["status"] == "error"]
print("cache errors:", len(bad)); sys.exit(1 if bad else 0)
PY
