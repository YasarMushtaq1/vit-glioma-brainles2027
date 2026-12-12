#!/bin/bash
#SBATCH --job-name=b24_fusion_segmamba
#SBATCH --partition=<PARTITION_GPU>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS_GPU>
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.log
# B24 addendum 11: step 4 of b24_stage2_segmamba.sbatch only (SegMamba + ViT base fusion, seeds 3/4/5, then lesion-wise
# and the fusion summary), after job 60635 completed steps 1-3 and failed in step 4. Validation only; no test scan is read.
# Steps 1-3 outputs are not touched. Every Python step under the quota guard (addendum 05).
set -euo pipefail
export PYTHONUNBUFFERED=1
V=$HOME/vit_specialists; B=$V/baselines; R=$V/results/baselines/b24_val
source $B/b24_quota_guard.sh
ev() { (source $V/env.sh >/dev/null; cd $V; guarded python "$@"); }
nvidia-smi -L
[ -f $R/truth_check.json ] || { echo "truth check missing"; exit 1; }
for NAME in segmamba_primary segmamba_notta segmamba_final segmamba_selected; do
  [ -f $R/$NAME/lesionwise.csv ] || { echo "step 3 incomplete: $NAME"; exit 1; }
done

done_all=1; for s in 3 4 5; do [ -f $R/fusion_segmamba_vit_seed$s/summary.json ] || done_all=0; done
[ $done_all = 1 ] || ev baselines/b24_fusion_val_segmamba.py --workers 24
for s in 3 4 5; do
  NAME=fusion_segmamba_vit_seed$s
  [ -f $R/$NAME/lesionwise.csv ] && continue
  (cd $V && guarded micromamba run -n bratsmetrics python baselines/b24_lesionwise.py --masks $R/$NAME/masks --out $R/$NAME/lesionwise.csv --workers 24)
done
(cd $V && guarded python3 baselines/b24_fusion_summary.py --baseline segmamba)
echo B24_FUSION_SEGMAMBA_DONE
