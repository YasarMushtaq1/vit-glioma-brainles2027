#!/bin/bash
#SBATCH --job-name=b1_test
#SBATCH --partition=<PARTITION_GPU>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS_GPU>
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x_%j.log
# B1 ONE-SHOT test (results/b25_b1/b1_test_plan.md). PART=A: setup + the 8 B24 check scans (validation) through the exact
# pipeline, compared with the stored validation intermediates (no test scan read). PART=B: lock, then the 255 test scans.
# Check tolerances and the downstream check: addendum 06 (check8_ref = stored validation intermediates).
# Probability caches are streamed in chunks of 32 and deleted after the features. Every step under the quota guard.
set -euo pipefail
export PYTHONUNBUFFERED=1
V=$HOME/vit_specialists; TMP=$V/baselines/nnunet/b1_test_tmp; W=$V/baselines/b24_test_tmp
source $V/baselines/b24_quota_guard.sh
ev() { (source $V/env.sh >/dev/null; cd $V; guarded python b25/b1_test.py "$@"); }
bm() { (cd $V && guarded micromamba run -n bratsmetrics python "$@"); }
nn() { (source $V/baselines/nnunet/nnunet_env.sh >/dev/null; cd $V; guarded python b25/b1_test_infer.py "$@"); }
nvidia-smi -L

run_set() {
  local S=$1; local D=$V/results/b25_b1/$([ $S = check ] && echo check8 || echo test)
  for F in 0 1 2 3 4; do
    [ -f $D/fold_$F.done ] && continue
    rm -rf $TMP; nn --model fold$F --records $W/${S}_records.json --input $TMP/input --out $TMP/pred
    ev stream --set $S --fold $F --pred $TMP/pred; rm -rf $TMP; touch $D/fold_$F.done
  done
  [ -f $D/folds_val_checks.json ] || ev finalize --set $S
  if [ ! -f $D/resencl.done ]; then
    rm -rf $TMP; nn --model resencl --records $W/${S}_records.json --input $TMP/input --out $TMP/pred
    ev resencl --set $S --pred $TMP/pred; rm -rf $TMP; touch $D/resencl.done
  fi
  N=$(source $V/env.sh >/dev/null; cd $V; python b25/b1_test.py nchunks --set $S)
  for K in $(seq 0 $((N - 1))); do
    [ -f $D/features_$K.done ] && continue
    ev cache --set $S --chunk $K
    bm b25/b1_test.py features --set $S --chunk $K; touch $D/features_$K.done
  done
  [ -f $D/decisions.json ] || ev decide --set $S
  [ -f $D/rows.done ] || { bm b25/b1_test.py rows --set $S; touch $D/rows.done; }
  for R in $D/rows/*/; do
    [ -f $R/lesionwise.csv ] || bm baselines/b24_lesionwise.py --masks $R/masks --out $R/lesionwise.csv --workers 32
  done
  bm b25/b1_test.py lwcheck --set $S
  ev score --set $S
}

mkdir -p $V/results/b25_b1/check8 $V/results/b25_b1/test
run_ref() {  # addendum 06: the 8 check scans from stored validation intermediates only
  local D=$V/results/b25_b1/check8_ref
  ev refbase --set ref
  ev decide --set ref
  bm b25/b1_test.py rows --set ref
  for R in $D/rows/*/; do bm baselines/b24_lesionwise.py --masks $R/masks --out $R/lesionwise.csv --workers 32; done
  ev score --set ref
}

if [ "${PART:-}" = "A" ]; then
  ev setup
  run_ref
  run_set check
  ev downstream
  echo B1_TEST_PART_A_DONE
elif [ "${PART:-}" = "B" ]; then
  if [ -f $V/results/b25_b1/test/attempt.lock ]; then
    [ "${B1_RESUME:-0}" = 1 ] || { echo "lock exists: resuming needs the owner's decision (B1_RESUME=1)"; exit 1; }
  else
    ev lock
  fi
  ev assert-locked
  run_set test
  ev report
  echo B1_TEST_DONE
else
  echo "set PART=A or PART=B"; exit 2
fi
