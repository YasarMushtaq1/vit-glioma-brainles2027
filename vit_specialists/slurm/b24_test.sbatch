#!/bin/bash
#SBATCH --job-name=b24_test
#SBATCH --partition=<PARTITION_GPU>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS_GPU>
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.log
# B24 ONE-SHOT test (results/baselines/b24_test_plan.md). PART=A: setup + 8-scan validation pipeline check (no test scan
# read). PART=B: lock, test inference, rows, scores, lesion-wise, report. Every Python step under the quota guard.
#   sbatch --export=ALL,PART=A ../b24_test.sbatch ;  sbatch --hold --export=ALL,PART=B --dependency=afterok:<A> ../b24_test.sbatch
set -euo pipefail
export PYTHONUNBUFFERED=1
V=$HOME/vit_specialists; B=$V/baselines; W=$B/b24_test_tmp; R=$V/results/baselines/b24_test
SM_MODEL=$B/segmamba/runs/run_001/model
source $B/b24_quota_guard.sh
ev() { (source $V/env.sh >/dev/null; cd $V; guarded python baselines/b24_test.py "$@"); }
nn() { (source $B/nnunet/nnunet_env.sh >/dev/null; cd $V; guarded python baselines/nnunet/b24_test_nnunet.py "$@"); }
sm() { (source $B/segmamba/segmamba_env.sh >/dev/null; guarded python $B/segmamba/b24_test_segmamba.py "$@"); }
BEST=$(ls $SM_MODEL | grep '^best_model_.*\.pt$')
nvidia-smi -L

run_set() {  # $1 = check|test: baseline inference for that set (SegMamba in chunks of 64 scans)
  local S=$1
  if [ ! -f $W/$S/nnunet_primary/timing.json ]; then
    rm -rf $W/$S/nnunet_input $W/$S/nnunet_primary
    nn --records $W/${S}_records.json --input $W/$S/nnunet_input --out $W/$S/nnunet_primary
    rm -rf $W/$S/nnunet_input
  fi
  (cd $V && python3 - "$W" "$S" <<'E'
import json, sys, pathlib
w, s = pathlib.Path(sys.argv[1]), sys.argv[2]
records = json.loads((w / f"{s}_records.json").read_text())
for k in range(0, len(records), 64):
    (w / s / f"chunk_{k // 64:02d}.json").write_text(json.dumps(records[k:k + 64]))
E
  )
  for C in $W/$S/chunk_*.json; do
    N=$(basename $C .json); DONE=$W/$S/$N.done
    [ -f $DONE ] && continue
    rm -rf $W/$S/work_$N
    sm --records $C --work $W/$S/work_$N --checkpoint $SM_MODEL/$BEST --out $W/$S/segmamba_primary --save-probabilities
    sm --records $C --work $W/$S/work_$N --checkpoint $SM_MODEL/b24_ckpt_ep1000.pt --out $W/$S/segmamba_selected --skip-prepare
    rm -rf $W/$S/work_$N; touch $DONE
  done
}

if [ "${PART:-}" = "A" ]; then
  ev setup
  run_set check
  ev members --set check
  ev score --set check
  echo B24_TEST_PART_A_DONE
elif [ "${PART:-}" = "B" ]; then
  if [ -f $R/attempt.lock ]; then
    [ "${B24_RESUME:-0}" = 1 ] || { echo "lock exists: resuming needs the owner's decision (B24_RESUME=1)"; exit 1; }
  else
    ev lock
  fi
  ev assert-locked
  run_set test
  [ -f $R/test/members_checks.json ] || ev members --set test
  rm -rf $W/test/segmamba_primary $W/test/segmamba_selected $W/test/work_*
  [ -f $R/test/score_checks.json ] || ev score --set test
  for D in $R/test/*/; do
    [ -d $D/masks ] || continue
    [ -f $D/lesionwise.csv ] || (cd $V && guarded micromamba run -n bratsmetrics python baselines/b24_lesionwise.py --masks $D/masks --out $D/lesionwise.csv --workers 32)
  done
  ev report
  echo B24_TEST_DONE
else
  echo "set PART=A or PART=B"; exit 2
fi
