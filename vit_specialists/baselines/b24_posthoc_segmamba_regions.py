"""B24 POST-HOC DIAGNOSTIC 01 (not pre-declared; changes no pre-declared result or selection). Validation only.

  source ~/vit_specialists/env.sh && python baselines/b24_posthoc_segmamba_regions.py [--workers 24]

SegMamba alone under the fusion's decision rule: per region, SegMamba primary region probability >= 0.5, no ViT. The
region probabilities are exactly the fusion's SegMamba member (segmamba_member from b24_fusion_val_segmamba.py, imported
unchanged: float16 softmax, ET = p3, TC = p1 + p3, WT = p1 + p2 + p3, moved to our 1 mm RAS space). The scored SegMamba row
(segmamba_primary) instead uses the argmax label map. Ground truth is taken from the segmamba_primary row's mask files and
checked against truth_check.json. Scorer = b24_fusion_val._score (standard Dice, HD95); the official lesion-wise metric is
run afterwards by slurm/b24_posthoc_segmamba_regions.sbatch.

Output: results/baselines/b24_val/posthoc_segmamba_region_rule/ (masks/, per_scan.csv, summary.json, voxel_diff.json:
per region, voxels where this rule and the scored argmax masks disagree).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baselines.b24_fusion_val import OUT, THRESHOLD, _score  # noqa: E402
from baselines.b24_fusion_val_segmamba import segmamba_member  # noqa: E402
from baselines.b24_metrics import REGIONS, aggregate, pack, unpack  # noqa: E402
from src.proposed.vit_seg_training import split_ids  # noqa: E402

ROW = OUT / "posthoc_segmamba_region_rule"
SCORED = OUT / "segmamba_primary/masks"


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    ids = split_ids("val")
    if sorted(ids) != sorted((ROOT / "baselines/splits/val_ids.txt").read_text().split()) or len(ids) != 204:
        raise SystemExit("validation id lists differ")
    truth_sha = json.loads((OUT / "truth_check.json").read_text())["truth_sha256"]
    (ROW / "masks").mkdir(parents=True, exist_ok=True)
    diff = {r: {"rule_only": 0, "argmax_only": 0, "scans_differing": 0} for r in REGIONS}
    ties = 0
    for index, case in enumerate(ids):
        entry = np.load(SCORED / f"{case}.npz")
        truth = torch.from_numpy(unpack({"shape": entry["truth__shape"], "bits": entry["truth__bits"]}))
        scored = torch.from_numpy(unpack({"shape": entry["pred__shape"], "bits": entry["pred__bits"]}))
        if hashlib.sha256(pack(truth)["bits"].tobytes()).hexdigest() != truth_sha[case]:
            raise RuntimeError(f"{case}: ground truth differs from the truth check")
        regions, decoded, case_ties, _ = segmamba_member(case)
        if not torch.equal(decoded, scored):  # same geometry check as the fusion (addendum 11)
            raise RuntimeError(f"{case}: label map does not reproduce the scored masks")
        ties += len(case_ties)
        rule = regions >= THRESHOLD
        for i, r in enumerate(REGIONS):
            a, b = int((rule[i] & ~scored[i]).sum()), int((scored[i] & ~rule[i]).sum())
            diff[r]["rule_only"] += a; diff[r]["argmax_only"] += b; diff[r]["scans_differing"] += int(a + b > 0)
        t, p = pack(truth), pack(rule)
        np.savez_compressed(ROW / "masks" / f"{case}.npz", truth__shape=t["shape"], truth__bits=t["bits"],
                            pred__shape=p["shape"], pred__bits=p["bits"])
        if (index + 1) % 25 == 0:
            print(f"{index + 1}/204 scans", flush=True)
    with get_context("spawn").Pool(args.workers) as pool:
        rows = pool.map(_score, [(c, str(ROW / "masks" / f"{c}.npz")) for c in ids], chunksize=2)
    with open(ROW / "per_scan.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summary = aggregate(rows)
    summary.update({"row": ROW.name, "status": "POST-HOC DIAGNOSTIC, not pre-declared",
                    "rule": "SegMamba primary region probability >= 0.5 per region, no ViT", "scans": len(rows),
                    "dice_only": False, "test_scans_accessed": 0})
    (ROW / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (ROW / "voxel_diff.json").write_text(json.dumps({"vs": "segmamba_primary scored argmax masks", "per_region": diff,
                                                     "float16_tie_voxels_seen": ties}, indent=2) + "\n")
    print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in summary.items()}), flush=True)
    print(json.dumps(diff), flush=True)


if __name__ == "__main__":
    main()
