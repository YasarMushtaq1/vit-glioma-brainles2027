#!/bin/bash
#SBATCH --job-name=b24_nn_s0
#SBATCH --partition=<PARTITION_GPU>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS_GPU>
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x_%j.log
# B24 Stage 0 (nnU-Net v2): convert train+val to raw Dataset240, plan + preprocess 3d_fullres, custom fold-0 split,
# 5-epoch smoke training (timing), smoke inference on 2 validation scans with and without mirroring.
set -euo pipefail
B=$HOME/vit_specialists/baselines
source $B/nnunet/nnunet_env.sh
nvidia-smi -L
python $B/nnunet/b24_nnunet_convert.py
[ -f $nnUNet_preprocessed/$DATASET_NAME/nnUNetPlans.json ] && [ -d $nnUNet_preprocessed/$DATASET_NAME/nnUNetPlans_3d_fullres ] || \
  nnUNetv2_plan_and_preprocess -d $DATASET_ID -c 3d_fullres --verify_dataset_integrity -np 32
python $B/nnunet/b24_nnunet_splits.py
# smoke: separate results folder so the real run starts clean
export nnUNet_results=$B/nnunet/smoke_results
nnUNetv2_train $DATASET_ID 3d_fullres 0 -tr nnUNetTrainer_5epochs 2>&1 | grep -vE "^\s*$" | tail -60
mkdir -p $B/smoke_preds/nnunet_in
for c in $(cat $B/splits/smoke_val2.txt); do for i in 0 1 2 3; do ln -sf $nnUNet_raw/$DATASET_NAME/imagesTr/${c}_000$i.nii.gz $B/smoke_preds/nnunet_in/; done; done
nnUNetv2_predict -i $B/smoke_preds/nnunet_in -o $B/smoke_preds/nnunet_tta -d $DATASET_ID -c 3d_fullres -f 0 -tr nnUNetTrainer_5epochs -chk checkpoint_best.pth
nnUNetv2_predict -i $B/smoke_preds/nnunet_in -o $B/smoke_preds/nnunet_notta -d $DATASET_ID -c 3d_fullres -f 0 -tr nnUNetTrainer_5epochs -chk checkpoint_best.pth --disable_tta
python -c "import torch, nnunetv2, importlib.metadata as m; print('versions torch', torch.__version__, 'nnunetv2', m.version('nnunetv2'))"
echo NNUNET_STAGE0_DONE
