#!/bin/bash
#SBATCH --job-name=b24_sm_s0
#SBATCH --partition=<PARTITION_GPU>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS_GPU>
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x_%j.log
# B24 Stage 0 (SegMamba): build envs, official preprocessing of train+val, smoke train + resume test, epoch timing,
# GT round-trip, smoke inference on 2 validation scans. Idempotent: finished steps are skipped on rerun.
set -euo pipefail
B=$HOME/vit_specialists/baselines; LOG=$B/logs; mkdir -p $LOG
eval "$(micromamba shell hook -s bash)"
micromamba env list | grep -q "^ *bratsmetrics " || bash $B/envs/setup_bratsmetrics_env.sh > $LOG/env_bratsmetrics.log 2>&1
micromamba run -n segmamba python -c "import mamba_ssm" 2>/dev/null || bash $B/envs/setup_segmamba_env.sh > $LOG/env_segmamba.log 2>&1
source $B/segmamba/segmamba_env.sh
source $B/b24_quota_guard.sh  # addendum 05: every step stops if free quota < 20 GiB
nvidia-smi -L
if [ ! -f $SEGMAMBA_WORK/.preprocessed ]; then
  guarded python $B/segmamba/b24_segmamba_prepare.py
  guarded python $SEGMAMBA_REPO/2_preprocessing_mri.py > $LOG/segmamba_preprocess.log 2>&1
  touch $SEGMAMBA_WORK/.preprocessed
fi
echo "preprocessed npz: $(find $SEGMAMBA_WORK/data/fullres/train -name '*.npz' | wc -l)"
head -2 $B/splits/val_ids.txt > $B/splits/smoke_val2.txt
guarded python $B/segmamba/b24_segmamba_predict.py --checkpoint none --cases $B/splits/smoke_val2.txt --data $SEGMAMBA_WORK/data/fullres/train --out $B/smoke_preds/roundtrip --gt-roundtrip
guarded python $B/segmamba/b24_segmamba_train.py --run smoke --smoke --smoke-steps 20 --smoke-epochs 2 2>&1 | grep -E "b24|resumed|mean_dice|data is|parameters" 
guarded python $B/segmamba/b24_segmamba_train.py --run smoke --smoke --smoke-steps 20 --smoke-epochs 4 2>&1 | grep -E "b24|resumed|mean_dice"
guarded python $B/segmamba/b24_segmamba_train.py --run timing --smoke --smoke-steps 250 --smoke-epochs 2 2>&1 | grep -E "b24|mean_dice"
CK=$(ls $B/segmamba/runs/smoke_smoke/model/best_model_*.pt | head -1)
guarded python $B/segmamba/b24_segmamba_predict.py --checkpoint $CK --cases $B/splits/smoke_val2.txt --data $SEGMAMBA_WORK/data/fullres/train --out $B/smoke_preds/segmamba_mirror
guarded python $B/segmamba/b24_segmamba_predict.py --checkpoint $CK --cases $B/splits/smoke_val2.txt --data $SEGMAMBA_WORK/data/fullres/train --out $B/smoke_preds/segmamba_nomirror --no-mirror
python -c "import torch, mamba_ssm, causal_conv1d, monai; print('versions torch', torch.__version__, 'cuda', torch.version.cuda, 'mamba_ssm', mamba_ssm.__version__, 'causal_conv1d', causal_conv1d.__version__)"
echo SEGMAMBA_STAGE0_DONE
