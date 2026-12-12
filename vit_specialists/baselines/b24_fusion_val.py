"""B24 Stage 2: baseline + ViT base fusion rows on the 204 validation scans (b16 env, 1 GPU). Validation only.

  source ~/vit_specialists/env.sh
  python baselines/b24_fusion_val.py --baseline nnunet [--workers 24]

Pre-declared rule (b24_predeclaration.md, "Baseline + ViT base fusion"): for ET, TC and WT separately,
fused = 1/2 baseline primary probability + 1/2 ViT base probability, mask = fused >= 0.5 (our tier (b) rule with the
baseline in place of B9*). One row per ViT seed (3, 4, 5): results/baselines/b24_val/fusion_<baseline>_vit_seed<s>/
(per_scan.csv, summary.json, masks/ for the lesion-wise stage), in the same format as b24_score_val.py.

Members
  nnU-Net: the primary row's saved region probabilities (val_predictions/nnunet_primary/<case>.npz, sigmoid, channels
           WT, TC, ET, SimpleITK array order z, y, x, original grid). Reordered to ET, TC, WT and x, y, z, given the
           affine of the scan's exported NIfTI as read by MONAI's LoadImage (the reader our label branch uses), then
           Orientation("RAS") and Spacing(1 mm, bilinear) -- the label branch's spatial steps (identity spacing here).
  ViT base: the frozen no-MAE base of each seed, loaded and run exactly as experiments/evaluate_b23_tiers.py
           (load_vit, vit_probabilities: sliding window 128^3, overlap 0.5, Gaussian, bf16, no TTA).

Checks (abort on the first failure):
  truth     the cached label of every scan hashes to the truth_check.json hash (= our evaluator's ground truth);
  geometry  nnU-Net's probabilities in our space, decoded with nnU-Net's own region rule (label c where region-c
            probability > 0.5, in regions_class_order WT, TC, ET), give exactly the nnunet_primary masks (0 voxels differ);
  ViT       every seed's base alone matches its recorded per-scan Dice (2e-3) and its recorded B23 tier (a) Dice (1e-4).
Writes results/baselines/b24_val/fusion_<baseline>_checks.json. No checkpoint is written; test scans accessed: 0.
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
from monai.data import MetaTensor
from monai.metrics import DiceMetric
from monai.transforms import LoadImage, Orientation, Spacing

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baselines.b24_metrics import REGIONS, aggregate, case_dice, hd95, pack, unpack  # noqa: E402
from experiments.evaluate_b23_tiers import load_vit, runs  # noqa: E402
from src.proposed.vit_seg_training import ValidationVolumes, split_ids, vit_probabilities  # noqa: E402

SEEDS = (3, 4, 5)
THRESHOLD, PER_SCAN_TOLERANCE, AGGREGATE_TOLERANCE = 0.5, 2e-3, 1e-4
OUT = ROOT / "results/baselines/b24_val"
RESULTS = ROOT / "results/proposed_method"
B23_SUMMARY = RESULTS / "b23_seed_replicates/validation/summary.json"
PRIMARY = {"nnunet": ROOT / "baselines/nnunet/val_predictions/nnunet_primary"}
PRIMARY_ROW = {"nnunet": "nnunet_primary"}


def nnunet_probabilities(case: str) -> torch.Tensor:
    """(3: ET, TC, WT, X, Y, Z) nnU-Net region probabilities in our evaluator space."""
    folder = PRIMARY["nnunet"]
    reference = LoadImage(image_only=True)(str(folder / f"{case}.nii.gz"))
    probabilities = np.load(folder / f"{case}.npz")["probabilities"]  # (WT, TC, ET, z, y, x)
    probabilities = np.ascontiguousarray(probabilities[[2, 1, 0]].transpose(0, 3, 2, 1)).astype(np.float32)
    if probabilities.shape[1:] != tuple(reference.shape):
        raise RuntimeError(f"{case}: probabilities {probabilities.shape} vs label map {tuple(reference.shape)}")
    tensor = MetaTensor(torch.from_numpy(probabilities), affine=reference.affine, meta=dict(reference.meta))
    tensor = Spacing(pixdim=(1.0, 1.0, 1.0), mode="bilinear")(Orientation(axcodes="RAS")(tensor))
    return torch.as_tensor(tensor)


def nnunet_decoded(p: torch.Tensor) -> torch.Tensor:
    """nnU-Net's own region decoding (label 1/2/3 where WT/TC/ET > 0.5, later regions overwrite), as ET/TC/WT masks."""
    et = p[0] > 0.5; tc = (p[1] > 0.5) | et; wt = (p[2] > 0.5) | tc
    return torch.stack([et, tc, wt])


class Members(torch.utils.data.Dataset):
    def __init__(self, ids, baseline):
        self.volumes, self.baseline = ValidationVolumes(ids), baseline

    def __len__(self):
        return len(self.volumes)

    def __getitem__(self, index):
        case, image, label = self.volumes[index]
        return case, image, label, nnunet_probabilities(case)


def _score(job: tuple) -> dict:
    case, path = job
    entry = np.load(path)
    truth = torch.from_numpy(unpack({"shape": entry["truth__shape"], "bits": entry["truth__bits"]}))
    predicted = torch.from_numpy(unpack({"shape": entry["pred__shape"], "bits": entry["pred__bits"]}))
    row = {"case": case, **{f"{r}_volume": int(truth[i].sum()) for i, r in enumerate(REGIONS)}}
    for i, region in enumerate(REGIONS):
        row[f"{region}_Dice"] = case_dice(predicted[i], truth[i])
        row[f"{region}_HD95"] = hd95(predicted[i], truth[i])
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", choices=tuple(PRIMARY), required=True); parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    ids = split_ids("val")
    val_ids = (ROOT / "baselines/splits/val_ids.txt").read_text().split()
    if sorted(ids) != sorted(val_ids) or len(ids) != 204:
        raise SystemExit("validation id lists differ")
    truth_check = json.loads((OUT / "truth_check.json").read_text())
    if not truth_check["all_equal"] or sorted(truth_check["truth_sha256"]) != sorted(ids):
        raise SystemExit("truth check missing or failed")
    primary_masks = OUT / PRIMARY_ROW[args.baseline] / "masks"
    rows_dir = {s: OUT / f"fusion_{args.baseline}_vit_seed{s}" for s in SEEDS}
    for folder in rows_dir.values():
        (folder / "masks").mkdir(parents=True, exist_ok=True)

    run_names = {s: runs(s)["base"] for s in SEEDS}
    recorded = {s: {r["case_ID"]: r for r in csv.DictReader((RESULTS / run_names[s] / "per_case_metrics.csv").open())} for s in SEEDS}
    recorded_tier_a = json.loads(B23_SUMMARY.read_text())["scores"]["(a) ViT base alone"]
    vits = {s: load_vit(run_names[s], 3) for s in SEEDS}
    base_metric = {s: DiceMetric(include_background=True, reduction="mean_batch") for s in SEEDS}
    worst = {s: 0.0 for s in SEEDS}
    loader = torch.utils.data.DataLoader(Members(ids, args.baseline), batch_size=1, shuffle=False, num_workers=8,
                                         collate_fn=lambda batch: batch[0])
    with torch.inference_mode():
        for index, (case, image, label, p_baseline) in enumerate(loader):
            truth = label.bool()
            if hashlib.sha256(pack(truth)["bits"].tobytes()).hexdigest() != truth_check["truth_sha256"][case]:
                raise RuntimeError(f"{case}: ground truth differs from the truth check")
            entry = np.load(primary_masks / f"{case}.npz")
            exported = torch.from_numpy(unpack({"shape": entry["pred__shape"], "bits": entry["pred__bits"]}))
            decoded = nnunet_decoded(p_baseline)
            if decoded.shape != exported.shape or not torch.equal(decoded, exported):
                differ = int((decoded != exported).sum()) if decoded.shape == exported.shape else -1
                raise RuntimeError(f"{case}: decoded baseline probabilities differ from its exported masks ({differ} voxels)")
            p_baseline, truth_gpu = p_baseline.cuda(), truth.cuda()
            for seed in SEEDS:
                base = vit_probabilities(vits[seed], image)
                if base.shape != p_baseline.shape or base.shape != truth_gpu.shape:
                    raise RuntimeError(f"{case}: member maps are not in one voxel space")
                alone = base >= THRESHOLD
                base_metric[seed](y_pred=alone[None], y=truth_gpu[None])
                for i, region in enumerate(REGIONS):
                    value, reference = case_dice(alone[i], truth_gpu[i]), float(recorded[seed][case][f"{region}_Dice"])
                    if np.isnan(value) and np.isnan(reference):
                        continue
                    difference = abs(value - reference) if np.isfinite(value) and np.isfinite(reference) else float("inf")
                    worst[seed] = max(worst[seed], difference)
                    if difference > PER_SCAN_TOLERANCE:
                        raise RuntimeError(f"{case}: seed {seed} ViT base {region} Dice {value:.6f} vs recorded {reference:.6f}")
                fused = (.5 * p_baseline + .5 * base) >= THRESHOLD
                t, p = pack(truth), pack(fused)
                np.savez_compressed(rows_dir[seed] / "masks" / f"{case}.npz", truth__shape=t["shape"], truth__bits=t["bits"],
                                    pred__shape=p["shape"], pred__bits=p["bits"])
            if (index + 1) % 25 == 0:
                print(f"{index + 1}/204 scans", flush=True)

    reproduction = {}
    for seed in SEEDS:
        values = base_metric[seed].aggregate().cpu().tolist()
        for region, value in zip(REGIONS, values):
            reference = recorded_tier_a[str(seed)][region]
            reproduction[f"seed {seed} {region}"] = {"recomputed": value, "recorded": reference, "abs_error": abs(value - reference)}
    if any(v["abs_error"] > AGGREGATE_TOLERANCE for v in reproduction.values()):
        raise RuntimeError(f"ViT base reproduction failed: {reproduction}")
    (OUT / f"fusion_{args.baseline}_checks.json").write_text(json.dumps({
        "baseline": args.baseline, "rule": "per region: 1/2 baseline primary + 1/2 ViT base, >= 0.5", "vit_runs": run_names,
        "truth_hash_check": "204/204 equal", "baseline_decoding_check": "204/204 scans, 0 voxels differ from the exported masks",
        "vit_per_scan_check": {"tolerance": PER_SCAN_TOLERANCE, "worst": worst},
        "vit_aggregate_check": {"tolerance": AGGREGATE_TOLERANCE, "values": reproduction},
        "validation_scans": len(ids), "test_scans_accessed": 0}, indent=2) + "\n")
    print(f"checks passed: ViT worst per-scan difference {max(worst.values()):.2e}, "
          f"worst aggregate difference {max(v['abs_error'] for v in reproduction.values()):.1e}", flush=True)

    context = get_context("spawn")
    for seed in SEEDS:
        folder = rows_dir[seed]
        with context.Pool(args.workers) as pool:
            rows = pool.map(_score, [(c, str(folder / "masks" / f"{c}.npz")) for c in ids], chunksize=2)
        with open(folder / "per_scan.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        summary = aggregate(rows)
        summary.update({"row": folder.name, "members": {"baseline": PRIMARY_ROW[args.baseline], "vit_base": run_names[seed]},
                        "scans": len(rows), "dice_only": False})
        (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in summary.items()}), flush=True)


if __name__ == "__main__":
    main()
