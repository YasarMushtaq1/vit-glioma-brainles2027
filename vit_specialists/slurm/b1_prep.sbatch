#!/bin/bash
#SBATCH --job-name=b1_prep
#SBATCH --partition=<PARTITION_GPU>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS_GPU>
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.log
# B25/B1 (pre-declaration §3): Dataset250 (792 training scans, 5 patient-grouped folds) and Dataset251 (ResEnc L,
# Dataset240's 996 cases and fold 0). Dataset240 is read only. Quota guard on every step.
set -euo pipefail
export PYTHONUNBUFFERED=1
V=$HOME/vit_specialists
source $V/baselines/b24_quota_guard.sh
source $V/baselines/nnunet/nnunet_env.sh >/dev/null
cd $V
guarded python b25/b1_datasets.py raw
[ -f $nnUNet_preprocessed/Dataset250_BraTS23GLI_train792/nnUNetPlans.json ] || guarded nnUNetv2_plan_and_preprocess -d 250 -c 3d_fullres -np 12 --verify_dataset_integrity
[ -f $nnUNet_preprocessed/Dataset251_BraTS23GLI_resencl/nnUNetResEncUNetLPlans.json ] || guarded nnUNetv2_plan_and_preprocess -d 251 -pl nnUNetPlannerResEncL -c 3d_fullres -np 12
guarded python b25/b1_datasets.py splits
du -sh $nnUNet_preprocessed/Dataset250_BraTS23GLI_train792 $nnUNet_preprocessed/Dataset251_BraTS23GLI_resencl
echo B1_PREP_DONE
