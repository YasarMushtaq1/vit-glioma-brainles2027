#!/bin/bash
#SBATCH --job-name=b26_pipeline
#SBATCH --partition=<PARTITION_GPU>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS_GPU>
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x_%j.log
# B26 (addendum 01): prepare -> nnU-Net official -> our rows + nnU-Net+ViT -> export checks on our validation -> official
# zips + checklists. Inference only on the official validation images (no labels exist). Quota guard on every step.
set -euo pipefail
export PYTHONUNBUFFERED=1
V=$HOME/vit_specialists
source $V/baselines/b24_quota_guard.sh
ev() { (source $V/env.sh >/dev/null; cd $V; guarded python "$@"); }
nvidia-smi -L
ev b26/b26_prepare.py --workers 16
[ "$(ls $V/b26_work/nnunet_official/*.npz 2>/dev/null | wc -l)" = 219 ] || (source $V/baselines/nnunet/nnunet_env.sh >/dev/null; cd $V; guarded python b26/b26_nnunet_official.py)
[ -f $V/b26_work/predict_ours_checks.json ] || ev b26/b26_predict_ours.py
[ -f $V/results/b26_official_validation/export_check_val.json ] || ev b26/b26_export.py check-val --workers 24
ev b26/b26_export.py official --workers 24
echo B26_PIPELINE_DONE
