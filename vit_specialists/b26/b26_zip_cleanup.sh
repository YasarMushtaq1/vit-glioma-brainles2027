#!/bin/bash
# B26 addendum 02: owner-approved deletion of the official validation zip after extraction (MD5 recorded). Login-node
# waiter: waits until b26_prepare.py has written prepare_checks.json (219 cases extracted, checked and cached), then
# writes a manifest and deletes the zip. If anything does not match, nothing is deleted.
set -uo pipefail
V=$HOME/vit_specialists
D=$V/data/official_val; Z=$D/ASNR-MICCAI-BraTS2023-GLI-Challenge-ValidationData.zip
C=$V/results/b26_official_validation/prepare_checks.json
M=$V/results/b26_official_validation/addendum_02_zip_manifest.json
while [ ! -f $C ]; do sleep 300; done
source $V/env.sh >/dev/null
python - <<EOF
import hashlib, json, os, sys, datetime
from pathlib import Path
zip_path, checks = Path("$Z"), json.loads(Path("$C").read_text())
log = Path("$D/download.log").read_text()
if checks["cases"] != 219 or "md5 ok: True" not in log:
    sys.exit("checks or MD5 record missing: nothing deleted")
cases = sorted(p for p in Path("$D/extracted").rglob("BraTS-GLI-*") if p.is_dir() and len(p.name.split("-")) == 4)
if len(cases) != 219 or any(len(list(c.glob("*.nii.gz"))) != 4 for c in cases):
    sys.exit("extracted folder incomplete: nothing deleted")
md5 = hashlib.md5()
with open(zip_path, "rb") as f:
    for b in iter(lambda: f.read(1 << 24), b""): md5.update(b)
manifest = {"approval": "owner, 2026-12-04: delete the official validation zip after B26 extraction (MD5 recorded)",
            "file": zip_path.name, "synapse_id": "syn51514110", "bytes": zip_path.stat().st_size, "md5": md5.hexdigest(),
            "download_md5_matched_synapse": True, "extracted_cases": 219, "cached_cases": checks["cached"] + checks["already_cached"],
            "deleted_utc": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"), "re_download": "synapse get syn51514110"}
Path("$M").write_text(json.dumps(manifest, indent=1) + "\n")
zip_path.unlink()
print("zip deleted; manifest written")
EOF
