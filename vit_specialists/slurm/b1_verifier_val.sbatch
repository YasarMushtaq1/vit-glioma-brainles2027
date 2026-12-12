#!/bin/bash
#SBATCH --job-name=b1_verifier_val
#SBATCH --partition=<PARTITION_GPU>
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QOS_GPU>
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.log
# B25/B1 §4-§7 on validation (out-of-fold; patient-grouped CV, addendum 03; scan-mod-5 sensitivity), after the fold maps
# (b1_folds_val.sbatch): features -> verifier and decisions -> row masks -> standard and official lesion-wise scores ->
# table and tests. Validation only; no test scan is read. Idempotent; every step under the quota guard.
set -euo pipefail
export PYTHONUNBUFFERED=1
V=$HOME/vit_specialists; VAL=$V/results/b25_b1/val
source $V/baselines/b24_quota_guard.sh
bm() { (cd $V && guarded micromamba run -n bratsmetrics python "$@"); }
ev() { (source $V/env.sh >/dev/null; cd $V; guarded python "$@"); }
[ -f $V/results/b25_b1/folds_val_checks.json ] || { echo "fold maps not finalized"; exit 1; }
[ -f $VAL/components.csv ] || bm b25/b1_features.py --workers 32
for S in patient scan_mod5; do [ -f $VAL/$S/decisions.json ] || ev b25/b1_verifier.py --scheme $S; done
[ -d $VAL/rows/R7_fixed_threshold_scanmod5 ] || bm b25/b1_rows.py --workers 32
ev b25/b1_score.py score --workers 24
for D in $VAL/rows/*/; do
  [ -f $D/lesionwise.csv ] || bm baselines/b24_lesionwise.py --masks $D/masks --out $D/lesionwise.csv --workers 32
done
ev b25/b1_score.py stats
echo B1_VERIFIER_VAL_DONE
