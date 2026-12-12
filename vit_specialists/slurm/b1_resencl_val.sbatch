#!/bin/bash
#SBATCH --job-name=b1_resencl_val
#SBATCH --partition=<PARTITION_GPU>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS_GPU>
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.log
# B25/B1 R8 and R9 on validation (pre-declaration §3.3, §6; addendum 04), after ResEnc L training (b1_train, Dataset251
# fold 0): ResEnc L inference -> our space (decoding check) -> R8 masks -> official lesion-wise of R8 -> features of the
# ResEnc L components (checked against R8's official lesion-wise) -> verifier S+N+F+V, patient CV -> R9 masks -> scores ->
# full table with claim 4 and Holm over 9. Also re-checks that the default (nnU-Net) feature mode still reproduces run 1.
# Validation only; every step under the quota guard; code hashes checked first.
set -euo pipefail
export PYTHONUNBUFFERED=1
V=$HOME/vit_specialists; VAL=$V/results/b25_b1/val; TMP=$V/baselines/nnunet/val_predictions/b1_resencl_tmp
source $V/baselines/b24_quota_guard.sh
(cd $V && sha256sum -c results/b25_b1/code_hashes_val_run2.sha256)
bm() { (cd $V && guarded micromamba run -n bratsmetrics python "$@"); }
ev() { (source $V/env.sh >/dev/null; cd $V; guarded python "$@"); }
nvidia-smi -L
if [ ! -f $V/results/b25_b1/resencl_val_checks.json ]; then
  rm -rf $TMP
  (source $V/baselines/nnunet/nnunet_env.sh >/dev/null; cd $V; guarded python b25/b1_resencl_infer.py --out $TMP)
  cp $TMP/timing.json $V/results/b25_b1/resencl_timing.json
  ev b25/b1_resencl_val.py --pred $TMP
  rm -rf $TMP
fi
[ -d $VAL/rows/R8_resencl/masks ] || bm b25/b1_resencl_rows.py r8 --workers 32
[ -f $VAL/rows/R8_resencl/lesionwise.csv ] || bm baselines/b24_lesionwise.py --masks $VAL/rows/R8_resencl/masks --out $VAL/rows/R8_resencl/lesionwise.csv --workers 32
[ -f $V/results/b25_b1/val_resencl/components.csv ] || bm b25/b1_features.py --base resencl --workers 32
[ -f $V/results/b25_b1/val_resencl/patient/decisions.json ] || ev b25/b1_verifier.py --base resencl --scheme patient
[ -d $VAL/rows/R9_resencl_b1/masks ] || bm b25/b1_resencl_rows.py r9 --workers 32
[ -f $VAL/rows/R9_resencl_b1/lesionwise.csv ] || bm baselines/b24_lesionwise.py --masks $VAL/rows/R9_resencl_b1/masks --out $VAL/rows/R9_resencl_b1/lesionwise.csv --workers 32
# Re-check: the default feature mode of the modified b1_features.py reproduces run 1 byte for byte.
RECHECK=$V/results/b25_b1/val_recheck_run2
[ -f $RECHECK/components.csv ] || bm b25/b1_features.py --workers 32 --out $RECHECK
cmp $RECHECK/components.csv $VAL/components.csv && cmp $RECHECK/scans.csv $VAL/scans.csv && echo "run-1 features reproduced exactly"
ev b25/b1_score.py score --workers 24
for F in json md; do [ -f $VAL/b1_val_table_run1.$F ] || cp $VAL/b1_val_table.$F $VAL/b1_val_table_run1.$F; done
ev b25/b1_score.py stats
echo B1_RESENCL_VAL_DONE
