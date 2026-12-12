"""B24 Stage 2 (addendum 09): SegMamba + ViT base fusion rows on the 204 validation scans (b16 env, 1 GPU). Validation only.

  source ~/vit_specialists/env.sh && python baselines/b24_fusion_val_segmamba.py [--workers 24]

The same pre-declared rule and outputs as baselines/b24_fusion_val.py (addendum 08; its scoring function, constants and
ViT loading are imported unchanged): per region, fused = 1/2 SegMamba primary + 1/2 ViT base, mask = fused >= 0.5; one
row per ViT seed (3, 4, 5) in results/baselines/b24_val/fusion_segmamba_vit_seed<s>/, plus fusion_segmamba_checks.json.

SegMamba member (pre-declaration): softmax over its 4 labels (saved by b24_segmamba_stage2.py with
--save-probabilities, SimpleITK order z, y, x, original grid), converted to regions ET = p(3), TC = p(1) + p(3),
WT = p(1) + p(2) + p(3); reordered to ET, TC, WT and x, y, z; given the affine of the scan's exported label map as read by
MONAI LoadImage; then Orientation("RAS") and Spacing(1 mm, bilinear) -- the label branch's spatial steps.
Checks (abort on the first failure): truth hash; geometry -- the argmax label of the saved probabilities, moved the same
way and turned into ET/TC/WT masks, equals the segmamba_primary row's scored masks exactly (0 voxels); ViT base alone
matches its recorded per-scan Dice (2e-3) and recorded B23 tier (a) Dice (1e-4).

Addendum 11 (changed after the first run, job 60635, failed this check on BraTS-GLI-00054-000): the geometry check decodes
the saved label map (<case>.nii.gz, argmax of the float32 softmax: the scored prediction) instead of the argmax of the
float16 probability copy, still 0 voxels allowed. New check: every voxel where the float16 argmax differs from the label
map must be an exact float16 tie between those two labels; any other mismatch aborts. Tie voxels and the fusion's values
at them are recorded in fusion_segmamba_checks.json. The fusion rule and its input are unchanged.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from monai.data import MetaTensor
from monai.metrics import DiceMetric
from monai.transforms import LoadImage, Orientation, Spacing

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baselines.b24_fusion_val import (AGGREGATE_TOLERANCE, B23_SUMMARY, OUT, PER_SCAN_TOLERANCE, RESULTS, SEEDS,  # noqa: E402
                                      THRESHOLD, _score)
from baselines.b24_metrics import REGIONS, aggregate, case_dice, pack, unpack  # noqa: E402
from experiments.evaluate_b23_tiers import load_vit, runs  # noqa: E402
from src.proposed.vit_seg_training import ValidationVolumes, split_ids, vit_probabilities  # noqa: E402

PRIMARY = ROOT / "baselines/segmamba/val_predictions/segmamba_primary"


def to_our_space(array_zyx: np.ndarray, case: str, mode: str) -> torch.Tensor:
    reference = LoadImage(image_only=True)(str(PRIMARY / f"{case}.nii.gz"))
    data = np.ascontiguousarray(array_zyx.transpose(0, 3, 2, 1)).astype(np.float32)
    if data.shape[1:] != tuple(reference.shape):
        raise RuntimeError(f"{case}: {data.shape} vs label map {tuple(reference.shape)}")
    tensor = MetaTensor(torch.from_numpy(data), affine=reference.affine, meta=dict(reference.meta))
    return torch.as_tensor(Spacing(pixdim=(1.0, 1.0, 1.0), mode=mode)(Orientation(axcodes="RAS")(tensor)))


def float16_ties(p16: np.ndarray, label_zyx: np.ndarray, case: str) -> list[dict]:
    """Addendum 11: every voxel where the float16 argmax differs from the saved label map must be an exact float16 tie
    between those two labels (both equal to the voxel's maximum). Any other mismatch aborts the run."""
    argmax16 = p16.argmax(0)
    ties = []
    for z, y, x in zip(*np.nonzero(argmax16 != label_zyx)):
        a, m = int(argmax16[z, y, x]), int(label_zyx[z, y, x])
        v = p16[:, z, y, x]
        if not (v[a] == v[m] == v.max()):
            raise RuntimeError(f"{case}: voxel {(z, y, x)} float16 argmax {a} vs label map {m} is not an exact float16 tie "
                               f"({[float(t) for t in v]})")
        ties.append({"case": case, "zyx": [int(z), int(y), int(x)], "float16_argmax": a, "label_map": m,
                     "float16_probabilities_bg_ncr_ed_et": [float(t) for t in v]})
    return ties


def segmamba_member(case: str) -> tuple[torch.Tensor, torch.Tensor, list[dict], torch.Tensor]:
    p16 = np.load(PRIMARY / f"{case}.npz")["probabilities"]  # float16 (4, z, y, x): BG, NCR, ED, ET
    p = p16.astype(np.float32)
    regions = np.stack([p[3], p[1] + p[3], p[1] + p[2] + p[3]])
    # Addendum 11: the geometry check decodes the saved label map (the scored prediction, argmax of the float32
    # softmax), not the argmax of the float16 copy; float16 rounding can tie two labels at a voxel.
    label_zyx = np.asarray(nib.load(str(PRIMARY / f"{case}.nii.gz")).dataobj).transpose(2, 1, 0)
    if label_zyx.shape != p.shape[1:]:
        raise RuntimeError(f"{case}: label map {label_zyx.shape} vs probabilities {p.shape[1:]}")
    ties = float16_ties(p16, label_zyx, case)
    lab = to_our_space(label_zyx.astype(np.float32)[None], case, "nearest")[0]
    decoded = torch.stack([lab == 3, (lab == 1) | (lab == 3), lab > 0])
    marker = np.zeros((1, *label_zyx.shape), dtype=np.float32)
    for t in ties:
        marker[(0, *t["zyx"])] = 1.0
    marker_ours = to_our_space(marker, case, "nearest")[0] > 0.5
    if int(marker_ours.sum()) != len(ties):
        raise RuntimeError(f"{case}: tie voxels not mapped one-to-one into our space")
    return to_our_space(regions, case, "bilinear"), decoded, ties, marker_ours


class Members(torch.utils.data.Dataset):
    def __init__(self, ids):
        self.volumes = ValidationVolumes(ids)

    def __len__(self):
        return len(self.volumes)

    def __getitem__(self, index):
        case, image, label = self.volumes[index]
        return (case, image, label, *segmamba_member(case))


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    ids = split_ids("val")
    if sorted(ids) != sorted((ROOT / "baselines/splits/val_ids.txt").read_text().split()) or len(ids) != 204:
        raise SystemExit("validation id lists differ")
    truth_check = json.loads((OUT / "truth_check.json").read_text())
    rows_dir = {s: OUT / f"fusion_segmamba_vit_seed{s}" for s in SEEDS}
    for folder in rows_dir.values():
        (folder / "masks").mkdir(parents=True, exist_ok=True)
    run_names = {s: runs(s)["base"] for s in SEEDS}
    recorded = {s: {r["case_ID"]: r for r in csv.DictReader((RESULTS / run_names[s] / "per_case_metrics.csv").open())} for s in SEEDS}
    recorded_tier_a = json.loads(B23_SUMMARY.read_text())["scores"]["(a) ViT base alone"]
    vits = {s: load_vit(run_names[s], 3) for s in SEEDS}
    metric = {s: DiceMetric(include_background=True, reduction="mean_batch") for s in SEEDS}
    worst = {s: 0.0 for s in SEEDS}
    all_ties = []
    loader = torch.utils.data.DataLoader(Members(ids), batch_size=1, shuffle=False, num_workers=8, collate_fn=lambda b: b[0])
    with torch.inference_mode():
        for index, (case, image, label, p_base, decoded, ties, marker) in enumerate(loader):
            truth = label.bool()
            if hashlib.sha256(pack(truth)["bits"].tobytes()).hexdigest() != truth_check["truth_sha256"][case]:
                raise RuntimeError(f"{case}: ground truth differs from the truth check")
            entry = np.load(OUT / "segmamba_primary/masks" / f"{case}.npz")
            exported = torch.from_numpy(unpack({"shape": entry["pred__shape"], "bits": entry["pred__bits"]}))
            if decoded.shape != exported.shape or not torch.equal(decoded, exported):
                raise RuntimeError(f"{case}: SegMamba label map does not reproduce the scored masks")
            tie_xyz = [tuple(int(i) for i in v) for v in torch.nonzero(marker).tolist()] if ties else []
            p_base, truth_gpu = p_base.cuda(), truth.cuda()
            for seed in SEEDS:
                base = vit_probabilities(vits[seed], image)
                if base.shape != p_base.shape:
                    raise RuntimeError(f"{case}: member maps are not in one voxel space")
                alone = base >= THRESHOLD
                metric[seed](y_pred=alone[None], y=truth_gpu[None])
                for i, region in enumerate(REGIONS):
                    value, reference = case_dice(alone[i], truth_gpu[i]), float(recorded[seed][case][f"{region}_Dice"])
                    if np.isnan(value) and np.isnan(reference):
                        continue
                    diff = abs(value - reference) if np.isfinite(value) and np.isfinite(reference) else float("inf")
                    worst[seed] = max(worst[seed], diff)
                    if diff > PER_SCAN_TOLERANCE:
                        raise RuntimeError(f"{case}: seed {seed} ViT base {region} {value:.6f} vs recorded {reference:.6f}")
                fused_p = .5 * p_base + .5 * base
                fused = fused_p >= THRESHOLD
                for t_entry, xyz in zip(ties, tie_xyz):  # addendum 11: what the fusion does at each tie voxel
                    def regions_of(label):
                        return [label == 3, label in (1, 3), label > 0]
                    t_entry.setdefault("ours_xyz", list(xyz))
                    t_entry.setdefault("segmamba_region_probability_et_tc_wt",
                                       [round(float(p_base[(i, *xyz)]), 6) for i in range(3)])
                    t_entry.setdefault("regions_if_label_map_wins", regions_of(t_entry["label_map"]))
                    t_entry.setdefault("regions_if_float16_argmax_wins", regions_of(t_entry["float16_argmax"]))
                    t_entry.setdefault("scored_segmamba_mask_et_tc_wt", [bool(decoded[(i, *xyz)]) for i in range(3)])
                    t_entry.setdefault("fused", {})[str(seed)] = {
                        "vit_et_tc_wt": [round(float(base[(i, *xyz)]), 6) for i in range(3)],
                        "fused_probability_et_tc_wt": [round(float(fused_p[(i, *xyz)]), 6) for i in range(3)],
                        "fused_mask_et_tc_wt": [bool(fused[(i, *xyz)]) for i in range(3)]}
                t, p = pack(truth), pack(fused)
                np.savez_compressed(rows_dir[seed] / "masks" / f"{case}.npz", truth__shape=t["shape"], truth__bits=t["bits"],
                                    pred__shape=p["shape"], pred__bits=p["bits"])
            all_ties.extend(ties)
            if (index + 1) % 25 == 0:
                print(f"{index + 1}/204 scans", flush=True)
    reproduction = {}
    for seed in SEEDS:
        for region, value in zip(REGIONS, metric[seed].aggregate().cpu().tolist()):
            ref = recorded_tier_a[str(seed)][region]
            reproduction[f"seed {seed} {region}"] = {"recomputed": value, "recorded": ref, "abs_error": abs(value - ref)}
    if any(v["abs_error"] > AGGREGATE_TOLERANCE for v in reproduction.values()):
        raise RuntimeError(f"ViT base reproduction failed: {reproduction}")
    (OUT / "fusion_segmamba_checks.json").write_text(json.dumps({
        "baseline": "segmamba", "rule": "per region: 1/2 SegMamba primary + 1/2 ViT base, >= 0.5", "vit_runs": run_names,
        "truth_hash_check": "204/204 equal",
        "baseline_decoding_check": "204/204 scans, 0 voxels differ (saved label map vs scored masks; addendum 11)",
        "float16_tie_check": {
            "rule": "every voxel where the float16 argmax differs from the saved label map is an exact float16 tie between "
                    "those two labels at the voxel maximum; any other mismatch aborts (addendum 11)",
            "tie_voxels": len(all_ties), "scans": sorted({t["case"] for t in all_ties}),
            "fusion_tie_break": "none needed: the fusion reads region probabilities (ET = p3, TC = p1 + p3, "
                                "WT = p1 + p2 + p3) from the float16 softmax and never takes an argmax over labels, so its "
                                "input at a tie voxel is the same whichever label wins",
            "fused_mask_differs_from_scored_segmamba_mask": {
                str(s): sum(t["fused"][str(s)]["fused_mask_et_tc_wt"] != t["scored_segmamba_mask_et_tc_wt"] for t in all_ties)
                for s in SEEDS},
            "voxels": all_ties},
        "vit_per_scan_check": {"tolerance": PER_SCAN_TOLERANCE, "worst": worst},
        "vit_aggregate_check": {"tolerance": AGGREGATE_TOLERANCE, "values": reproduction},
        "validation_scans": len(ids), "test_scans_accessed": 0}, indent=2) + "\n")
    context = get_context("spawn")
    for seed in SEEDS:
        folder = rows_dir[seed]
        with context.Pool(args.workers) as pool:
            rows = pool.map(_score, [(c, str(folder / "masks" / f"{c}.npz")) for c in ids], chunksize=2)
        with open(folder / "per_scan.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        summary = aggregate(rows)
        summary.update({"row": folder.name, "members": {"baseline": "segmamba_primary", "vit_base": run_names[seed]},
                        "scans": len(rows), "dice_only": False})
        (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in summary.items()}), flush=True)


if __name__ == "__main__":
    main()
