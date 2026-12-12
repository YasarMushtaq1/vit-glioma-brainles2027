#!/bin/bash
#SBATCH --job-name=b24_s2_nnunet
#SBATCH --partition=<PARTITION_GPU>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS_GPU>
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x_%j.log
# B24 Stage 2 (nnU-Net), validation only (204 scans of val_ids.txt; no test scan is read):
#  0. ground-truth check: label branch == evaluator ground truth on all 204 validation scans
#  1. whole-scan selection: every saved checkpoint, no mirroring, standard Dice (predictions deleted after scoring)
#  2. reported rows: primary (checkpoint_best, mirroring, + probabilities for fusion), no TTA (checkpoint_best),
#     final (checkpoint_final, mirroring), whole-scan selected (chosen checkpoint, mirroring) -- full metrics
#  3. official lesion-wise metric on the reported rows
# Idempotent: finished steps are skipped on resubmission. Every Python step runs under the quota guard (addendum 05).
set -euo pipefail
export PYTHONUNBUFFERED=1
V=$HOME/vit_specialists; B=$V/baselines; R=$V/results/baselines/b24_val; P=$B/nnunet/val_predictions
source $B/b24_quota_guard.sh
mkdir -p $R $P
nn() { (source $B/nnunet/nnunet_env.sh >/dev/null; cd $V; guarded python "$@"); }
ev() { (source $V/env.sh >/dev/null; cd $V; guarded python "$@"); }
nvidia-smi -L

# 0
[ -f $R/truth_check.json ] || ev baselines/b24_score_val.py --truth-check --workers 24

# 1
ORDER=$R/select_nnunet_order.txt; : > $ORDER.tmp
for e in $(seq 50 50 950); do printf "checkpoint_ep%04d.pth %d\n" $e $e >> $ORDER.tmp; done
echo "checkpoint_best.pth 985" >> $ORDER.tmp; echo "checkpoint_final.pth 1000" >> $ORDER.tmp
mv $ORDER.tmp $ORDER
while read -r -u 3 CK EP; do  # fd 3: python/micromamba must not consume the list
  [ -f $R/select_nnunet/$CK/summary.json ] && continue
  rm -rf $P/select_tmp
  nn baselines/nnunet/b24_nnunet_predict.py --checkpoint $CK --out $P/select_tmp --disable-tta
  ev baselines/b24_score_val.py --pred $P/select_tmp --row select_nnunet/$CK --labels nnunet --dice-only --workers 24
  cp $P/select_tmp/timing.json $R/select_nnunet/$CK/timing.json
  rm -rf $P/select_tmp
done 3< $ORDER
python3 $B/b24_select.py --baseline nnunet --order $ORDER
SEL=$(python3 -c "import json;print(json.load(open('$R/select_nnunet/selection.json'))['selected'])")
echo "selected: $SEL"

# 2
row() {  # row name, checkpoint, extra predict flags
  local NAME=$1 CK=$2; shift 2
  if [ ! -f $R/$NAME/summary.json ]; then
    nn baselines/nnunet/b24_nnunet_predict.py --checkpoint $CK --out $P/$NAME "$@"
    ev baselines/b24_score_val.py --pred $P/$NAME --row $NAME --labels nnunet --workers 24
    cp $P/$NAME/timing.json $R/$NAME/timing.json
  fi
}
row nnunet_primary checkpoint_best.pth --save-probabilities
row nnunet_notta checkpoint_best.pth --disable-tta
row nnunet_final checkpoint_final.pth
if [ "$SEL" = "checkpoint_best.pth" ]; then
  echo "selected = checkpoint_best: the whole-scan-selected row coincides with the primary row"
  echo '{"same_as": "nnunet_primary"}' > $R/nnunet_selected_same_as.json
else
  row nnunet_selected $SEL
fi

# 3
for NAME in nnunet_primary nnunet_notta nnunet_final nnunet_selected; do
  [ -d $R/$NAME/masks ] || continue
  [ -f $R/$NAME/lesionwise.csv ] && continue
  (cd $V && guarded micromamba run -n bratsmetrics python baselines/b24_lesionwise.py --masks $R/$NAME/masks --out $R/$NAME/lesionwise.csv --workers 24)
done
echo B24_STAGE2_NNUNET_DONE
