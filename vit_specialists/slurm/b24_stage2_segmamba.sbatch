#!/bin/bash
#SBATCH --job-name=b24_s2_segmamba
#SBATCH --partition=<PARTITION_GPU>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS_GPU>
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=20:00:00
#SBATCH --output=logs/%x_%j.log
# B24 Stage 2 (addendum 09), SegMamba, validation only (204 scans of val_ids.txt; no test scan is read):
#  1. whole-scan selection: every saved checkpoint (ep0050..ep1000 + best_model), no mirroring, standard Dice
#  2. rows: primary (best_model, mirroring, + probabilities), no TTA (best_model), final (final_model), selected
#  3. official lesion-wise metric on the rows
#  4. SegMamba + ViT base fusion (seeds 3/4/5), its lesion-wise metric and summary
# Idempotent; every Python step under the quota guard (addendum 05).
set -euo pipefail
export PYTHONUNBUFFERED=1
V=$HOME/vit_specialists; B=$V/baselines; R=$V/results/baselines/b24_val; P=$B/segmamba/val_predictions
RUN=$B/segmamba/runs/run_001/model
source $B/b24_quota_guard.sh
mkdir -p $R $P
sm() { (source $B/segmamba/segmamba_env.sh >/dev/null; guarded python $B/segmamba/b24_segmamba_stage2.py "$@"); }
ev() { (source $V/env.sh >/dev/null; cd $V; guarded python "$@"); }
nvidia-smi -L
[ -f $R/truth_check.json ] || { echo "truth check missing"; exit 1; }

# 1
ORDER=$R/select_segmamba_order.txt
python3 $B/segmamba/b24_segmamba_order.py --out $ORDER
while read -r -u 3 CK EP; do
  [ -f $R/select_segmamba/$CK/summary.json ] && continue
  rm -rf $P/select_tmp
  sm --checkpoint $RUN/$CK --out $P/select_tmp --no-mirror
  ev baselines/b24_score_val.py --pred $P/select_tmp --row select_segmamba/$CK --labels brats --dice-only --workers 24
  cp $P/select_tmp/timing.json $R/select_segmamba/$CK/timing.json
  rm -rf $P/select_tmp
done 3< $ORDER
python3 $B/b24_select.py --baseline segmamba --order $ORDER
SEL=$(python3 -c "import json;print(json.load(open('$R/select_segmamba/selection.json'))['selected'])")
BEST=$(ls $RUN | grep '^best_model_.*\.pt$'); FINAL=$(ls $RUN | grep '^final_model_.*\.pt$')
echo "selected: $SEL; best: $BEST; final: $FINAL"

# 2
row() {  # row name, checkpoint file, extra flags
  local NAME=$1 CK=$2; shift 2
  if [ ! -f $R/$NAME/summary.json ]; then
    sm --checkpoint $RUN/$CK --out $P/$NAME "$@"
    ev baselines/b24_score_val.py --pred $P/$NAME --row $NAME --labels brats --workers 24
    cp $P/$NAME/timing.json $R/$NAME/timing.json
  fi
}
row segmamba_primary $BEST --save-probabilities
row segmamba_notta $BEST --no-mirror
row segmamba_final $FINAL
if [ "$SEL" = "$BEST" ]; then
  echo '{"same_as": "segmamba_primary"}' > $R/segmamba_selected_same_as.json
else
  row segmamba_selected $SEL
fi

# 3
for NAME in segmamba_primary segmamba_notta segmamba_final segmamba_selected; do
  [ -d $R/$NAME/masks ] || continue
  [ -f $R/$NAME/lesionwise.csv ] && continue
  (cd $V && guarded micromamba run -n bratsmetrics python baselines/b24_lesionwise.py --masks $R/$NAME/masks --out $R/$NAME/lesionwise.csv --workers 24)
done

# 4
done_all=1; for s in 3 4 5; do [ -f $R/fusion_segmamba_vit_seed$s/summary.json ] || done_all=0; done
[ $done_all = 1 ] || ev baselines/b24_fusion_val_segmamba.py --workers 24
for s in 3 4 5; do
  NAME=fusion_segmamba_vit_seed$s
  [ -f $R/$NAME/lesionwise.csv ] && continue
  (cd $V && guarded micromamba run -n bratsmetrics python baselines/b24_lesionwise.py --masks $R/$NAME/masks --out $R/$NAME/lesionwise.csv --workers 24)
done
(cd $V && guarded python3 baselines/b24_fusion_summary.py --baseline segmamba)
echo B24_STAGE2_SEGMAMBA_DONE
