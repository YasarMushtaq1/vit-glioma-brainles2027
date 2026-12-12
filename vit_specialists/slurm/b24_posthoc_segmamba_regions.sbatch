#!/bin/bash
#SBATCH --job-name=b24_posthoc_sm
#SBATCH --partition=<PARTITION_GPU>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS_GPU>
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.log
# B24 POST-HOC DIAGNOSTIC 01 (not pre-declared): SegMamba alone under the fusion's region rule (>= 0.5, no ViT), its
# official lesion-wise metric, and the comparison table with the scored SegMamba row and the fusion rows.
# Runs after job 60781 (fusion rerun, addendum 11). Validation only. Writes only new posthoc_* outputs.
set -euo pipefail
export PYTHONUNBUFFERED=1
V=$HOME/vit_specialists; B=$V/baselines; R=$V/results/baselines/b24_val
source $B/b24_quota_guard.sh
NAME=posthoc_segmamba_region_rule
[ -f $R/$NAME/summary.json ] || (source $V/env.sh >/dev/null; cd $V; guarded python baselines/b24_posthoc_segmamba_regions.py --workers 24)
[ -f $R/$NAME/lesionwise.csv ] || (cd $V && guarded micromamba run -n bratsmetrics python baselines/b24_lesionwise.py --masks $R/$NAME/masks --out $R/$NAME/lesionwise.csv --workers 24)
(cd $V && guarded python3 baselines/b24_posthoc_segmamba_compare.py)
echo B24_POSTHOC_SEGMAMBA_DONE
