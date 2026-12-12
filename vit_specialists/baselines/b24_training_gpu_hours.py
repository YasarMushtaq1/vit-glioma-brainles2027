"""Training GPU-hours of the two B24 baselines, read from their own training logs (no model is touched).

  python3 baselines/b24_training_gpu_hours.py   ->  results/baselines/b24_training_gpu_hours.json

Definition (same for both, one GPU each): the sum of the logged per-epoch times over the 1000 training epochs of the
primary run. Each epoch is counted once: if an epoch was run again after a restart from a checkpoint, the last run is
kept (nnU-Net's training was restarted, see B24 addenda 02-03). Per-epoch times include each framework's in-training
validation; preprocessing, inference and the repeated epochs are excluded. stdlib only.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

VIT = Path(__file__).resolve().parents[1]
NN = VIT / "baselines/nnunet/nnUNet_results/Dataset240_BraTS23GLI_oursplit/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_0"
SM = VIT / "baselines/segmamba/runs/run_001/epoch_times.jsonl"
OUT = VIT / "results/baselines/b24_training_gpu_hours.json"
EPOCHS = 1000


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def nnunet():
    logs = sorted(NN.glob("training_log_*.txt"), key=lambda p: [int(x) for x in re.findall(r"\d+", p.name)])
    times, logged = {}, 0
    for log in logs:  # chronological order, so a later run of the same epoch overwrites the earlier one
        epoch = None
        for line in log.read_text().splitlines():
            if m := re.search(r": Epoch (\d+)\s*$", line):
                epoch = int(m.group(1))
            elif (m := re.search(r": Epoch time: ([\d.]+) s", line)) and epoch is not None:
                times[epoch] = float(m.group(1)); logged += 1
    missing = sorted(set(range(EPOCHS)) - set(times))
    if missing or len(times) != EPOCHS:
        raise SystemExit(f"nnU-Net: {len(times)} distinct epochs, missing {missing[:10]}")
    return {"gpu_hours": sum(times.values()) / 3600, "epochs": len(times), "epoch_times_logged": logged,
            "repeated_epochs_excluded": logged - len(times), "sources": {str(p.relative_to(VIT)): sha(p) for p in logs}}


def segmamba():
    rows = [json.loads(x) for x in SM.read_text().splitlines() if x.strip()]
    times = {r["epoch"]: r["total_s"] for r in rows}
    if sorted(times) != list(range(EPOCHS)):
        raise SystemExit(f"SegMamba: {len(times)} distinct epochs")
    return {"gpu_hours": sum(times.values()) / 3600, "epochs": len(times), "epoch_times_logged": len(rows),
            "repeated_epochs_excluded": len(rows) - len(times), "sources": {str(SM.relative_to(VIT)): sha(SM)}}


def main():
    out = {"definition": __doc__.split("\n\n")[1].replace("\n", " ").strip(), "nnunet_primary": nnunet(),
           "segmamba_primary": segmamba()}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    for k in ("nnunet_primary", "segmamba_primary"):
        e = out[k]
        print(f"{k}: {e['gpu_hours']:.2f} GPU-h over {e['epochs']} epochs ({e['repeated_epochs_excluded']} repeated excluded)")


if __name__ == "__main__":
    main()
