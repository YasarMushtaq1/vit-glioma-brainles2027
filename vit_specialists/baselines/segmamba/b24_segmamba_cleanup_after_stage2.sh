#!/bin/bash
# B24 addendum 10 (second deletion): after SegMamba Stage 2 (60635) leaves the queue, delete the 792 training .npy again
# (they were recreated by the official unpack_dataset); .npz/.pkl originals kept. Appends to the addendum 10 manifest.
set -uo pipefail
while squeue -h -j 60635 2>/dev/null | grep -q .; do sleep 300; done
cd $HOME/vit_specialists
python3 - <<PY
import hashlib, json, datetime
from pathlib import Path
D = Path("baselines/segmamba/work/data/fullres/train"); M = Path("results/baselines/b24_addendum_10_manifest.json")
ids = Path("baselines/splits/train_ids.txt").read_text().split()
if any(not (D / f"{i}.npz").exists() for i in ids): raise SystemExit("npz originals missing: nothing deleted")
npy = [D / f"{i}.npy" for i in ids if (D / f"{i}.npy").exists()]
rec = {"utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "count": len(npy),
       "bytes": sum(p.stat().st_size for p in npy), "names_sha256": hashlib.sha256("\n".join(sorted(p.name for p in npy)).encode()).hexdigest(),
       "reason": "recreated by the official unpack_dataset during Stage 2 (see addendum 10)"}
for p in npy: p.unlink()
m = json.loads(M.read_text()); m["second_deletion"] = rec; M.write_text(json.dumps(m, indent=1) + "\n")
print("second deletion:", rec["count"], "files,", round(rec["bytes"] / 2**30, 1), "GiB")
PY
beegfs-ctl --getquota --uid $(id -u) | tail -1
