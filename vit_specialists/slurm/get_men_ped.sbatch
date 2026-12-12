#!/bin/bash
#SBATCH --job-name=get_men_ped
#SBATCH --partition=<PARTITION_CPU>
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.log
# Downloads BraTS 2023 MEN and PED training + validation images (for MAE pretraining only).
# Re-runnable: finished sets are skipped; a complete partial download is MD5-checked and kept.
set -euo pipefail
cd ~/vit_specialists/data/external
for pair in MEN_train:syn51514055 MEN_val:syn51930467 PED_train:syn51615054 PED_val:syn51929861; do
  name=${pair%%:*}; sid=${pair##*:}
  if [ -d "$name" ] && [ "$(ls "$name" | wc -l)" -gt 0 ] && [ ! -d "_dl/$name" ]; then
    echo "$name already done: $(ls $name | wc -l) cases"; continue
  fi
  mkdir -p "_dl/$name" "$name"
  timeout 3h ~/envs/synapse/bin/python - "$sid" "_dl/$name" <<'PY'
import glob, hashlib, os, sys, synapseclient
sid, folder = sys.argv[1], sys.argv[2]
s = synapseclient.Synapse(skip_checks=True); s.login(silent=True)
entity = s.get(sid, downloadFile=False); handle = entity._file_handle
target = os.path.join(folder, entity.name)
for partial in glob.glob(os.path.join(folder, "*.synapse_download_*")):
    if os.path.getsize(partial) == handle["contentSize"]:
        md5 = hashlib.md5()
        with open(partial, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                md5.update(chunk)
        if md5.hexdigest() == handle["contentMd5"]:
            os.replace(partial, target); print("kept verified partial", target)
if not os.path.exists(target):
    s.get(sid, downloadLocation=folder, ifcollision="overwrite.local"); print("downloaded", target)
PY
  zip=$(ls _dl/$name/*.zip); unzip -q -o "$zip" -d "_dl/$name/x"
  find "_dl/$name/x" -mindepth 1 -maxdepth 3 -type d -name "BraTS-*-[0-9]*-[0-9]*" -exec mv -t "$name" {} +
  echo "$name cases: $(ls $name | wc -l)"; rm -rf "_dl/$name"
done
echo "done $(date)"
