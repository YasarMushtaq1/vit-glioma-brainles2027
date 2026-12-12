"""B25 Part A, step 2 (bratsmetrics env, CPU): per-scan, per-lesion and per-component error analysis of nnU-Net.

  micromamba run -n bratsmetrics python b25/b25_analyze.py [--workers 32]

Input: results/b25_diagnosis/cache/<case>.npz (b25_collect.py). Output in results/b25_diagnosis/tables/:
  per_scan.csv    Dice, Dice-loss decomposition, class confusion, lesion-wise Dice (+ FP-removal oracles), ViT Dice
  lesions.csv     every ground-truth lesion (official lesion definition), detected / Dice by nnU-Net and each ViT seed
  components.csv  every nnU-Net predicted component: volume, TP/FP (official matching), probability and ViT features
  calibration.npz reliability histograms of nnU-Net region probabilities (brain voxels)

Lesion matching = the official BraTS 2023 lesion-wise rule (BraTS-GLI: 26-connected components, GT lesions merged when
their 3-iteration dilations (structure generate_binary_structure(3, 2)) touch, a GT lesion is matched by every predicted
component intersecting its dilation, FP = predicted components matching no GT lesion, GT lesions <= 50 voxels left out
unless detected, FP penalised with Dice 0). It is re-implemented here with the official helper functions
(get_GTseg_combinedByDilation, dice) so per-lesion details are available; it must reproduce the official per-scan
lesion-wise Dice of the B24 nnunet_primary row (results/baselines/b24_val/nnunet_primary/lesionwise.csv) to 1e-9 on every
scan and region, or the run aborts.

Dice-loss decomposition (per region, scans with a non-empty reference): 1 - Dice = (FP + FN) / (2TP + FP + FN), so every
error voxel costs 1 / (2TP + FP + FN). Error voxels are split into
  fp_fragment  FP voxels in predicted components that match no GT lesion (official FP lesions)
  fn_missed    FN voxels in GT lesions that no predicted component matches (official FN lesions)
  boundary     other FP/FN voxels within 2 mm of the GT boundary (FP: distance to GT <= 2; FN: depth inside GT <= 2)
  interior     the remaining FP/FN voxels (gross shape / location errors inside matched lesions)
Class confusion: 4-class maps BG / ED (WT \\ TC) / NCR (TC \\ ET) / ET from the nested masks; 4 x 4 voxel counts.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import cc3d
import numpy as np
import scipy.ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
METRICS_REPO = Path(os.environ.get("BRATS_METRICS_REPO", ROOT / "baselines/BraTS-2023-Metrics"))
sys.path.insert(0, str(METRICS_REPO))
import metrics as official  # noqa: E402

REGIONS = ("ET", "TC", "WT")
SEEDS = (3, 4, 5)
CACHE = ROOT / "results/b25_diagnosis/cache"
OUT = ROOT / "results/b25_diagnosis/tables"
B24 = ROOT / "results/baselines/b24_val"
STRUCT = ndi.generate_binary_structure(3, 2)
DILATION, MIN_LESION = 3, 50
FP_ORACLE_SIZES = (50, 200, 1000)
SIZE_BINS = ((0, 50, "<50"), (50, 200, "50-200"), (200, 1000, "200-1000"), (1000, 10 ** 9, ">1000"))
CAL_BINS = 20
CLASSES = ("BG", "ED", "NCR", "ET")


def unpack(entry, key):
    shape = tuple(int(s) for s in entry[f"{key}__shape"])
    return np.unpackbits(entry[f"{key}__bits"], count=int(np.prod(shape))).reshape(shape).astype(bool)


def size_bin(volume: int) -> str:
    return next(name for lo, hi, name in SIZE_BINS if lo <= volume < hi)


def gt_lesions(gt: np.ndarray) -> np.ndarray:
    """Official GT lesion labels (components merged by dilation)."""
    gt_cc = cc3d.connected_components(gt.astype(np.uint8), connectivity=26)
    dilated_cc = cc3d.connected_components(ndi.binary_dilation(gt, structure=STRUCT, iterations=DILATION).astype(np.uint8),
                                           connectivity=26)
    return official.get_GTseg_combinedByDilation(gt_dilated_cc_mat=dilated_cc, gt_label_cc=gt_cc)


def match(pred: np.ndarray, lesions: np.ndarray) -> dict:
    """Official lesion-wise matching of a binary prediction against official GT lesion labels."""
    pred_cc = cc3d.connected_components(pred.astype(np.uint8), connectivity=26)
    comp_vol = np.bincount(pred_cc.ravel())
    rows, tp_comps = [], set()
    for label, box in enumerate(ndi.find_objects(lesions), start=1):
        if box is None:
            continue
        box = tuple(slice(max(s.start - DILATION - 1, 0), s.stop + DILATION + 1) for s in box)
        lesion = lesions[box] == label
        dilated = ndi.binary_dilation(lesion, structure=STRUCT, iterations=DILATION)
        hits = np.unique(pred_cc[box][dilated]); hits = hits[hits != 0]
        tp_comps.update(int(h) for h in hits)
        volume = int(lesion.sum())
        inter = int((np.isin(pred_cc[box], hits) & lesion).sum()) if len(hits) else 0
        dice = 2.0 * inter / (int(comp_vol[hits].sum()) + volume)
        rows.append({"lesion": label, "volume": volume, "detected": bool(len(hits)), "dice": dice, "n_comps": int(len(hits))})
    fp = [c for c in range(1, len(comp_vol)) if c not in tp_comps]
    return {"lesions": rows, "fp": fp, "pred_cc": pred_cc, "comp_vol": comp_vol}


def lw_dice(m: dict, drop_fp_below: int = 0) -> float:
    kept = [r["dice"] for r in m["lesions"] if r["volume"] > MIN_LESION]
    n_fp = sum(1 for c in m["fp"] if m["comp_vol"][c] >= drop_fp_below)
    denominator = len(kept) + n_fp
    return 1.0 if denominator == 0 else float(np.sum(kept)) / denominator


def classes(m: np.ndarray) -> np.ndarray:
    et, tc, wt = m
    out = np.zeros(et.shape, np.uint8)
    out[wt] = 1; out[tc] = 2; out[et] = 3
    return out


def analyse(path: Path) -> dict:
    case = path.stem
    entry = np.load(path)
    truth, nn, brain = unpack(entry, "truth"), unpack(entry, "nnunet"), unpack(entry, "brain")[0]
    vit = {s: unpack(entry, f"vit_s{s}") for s in SEEDS}
    p_nn, p_vit = entry["nnunet_prob"].astype(np.float32), entry["vit_prob_mean"].astype(np.float32)
    scan = {"case": case, "timepoint": case.rsplit("-", 1)[1]}
    lesion_rows, comp_rows = [], []
    calibration = np.zeros((3, CAL_BINS, 3))  # region, bin, (count, sum p, sum y)
    for i, region in enumerate(REGIONS):
        gt, pr = truth[i], nn[i]
        tp, fp_v, fn_v = int((gt & pr).sum()), int((pr & ~gt).sum()), int((gt & ~pr).sum())
        scan[f"{region}_volume"], scan[f"{region}_pred_volume"] = int(gt.sum()), int(pr.sum())
        denominator = 2 * tp + fp_v + fn_v
        scan[f"{region}_Dice"] = float("nan") if denominator == 0 else 2 * tp / denominator
        lesions = gt_lesions(gt)
        m = match(pr, lesions)
        scan[f"{region}_n_lesions"] = len(m["lesions"]); scan[f"{region}_n_lesions_gt50"] = sum(r["volume"] > MIN_LESION for r in m["lesions"])
        scan[f"{region}_LW_Dice"] = lw_dice(m)
        for size in FP_ORACLE_SIZES:
            scan[f"{region}_LW_Dice_noFP<{size}"] = lw_dice(m, drop_fp_below=size)
        scan[f"{region}_LW_Dice_noFP"] = lw_dice(m, drop_fp_below=10 ** 9)
        scan[f"{region}_n_FP"] = len(m["fp"])
        scan[f"{region}_n_FN"] = sum((not r["detected"]) and r["volume"] > MIN_LESION for r in m["lesions"])
        # Dice-loss decomposition
        fp_comp_mask = np.isin(m["pred_cc"], m["fp"]) if m["fp"] else np.zeros_like(pr)
        missed = [r["lesion"] for r in m["lesions"] if not r["detected"]]
        missed_mask = np.isin(lesions, missed) if missed else np.zeros_like(gt)
        fp_vox, fn_vox = pr & ~gt, gt & ~pr
        dist_out = ndi.distance_transform_edt(~gt) if gt.any() else np.full(gt.shape, np.inf)
        depth_in = ndi.distance_transform_edt(gt)
        rest_fp, rest_fn = fp_vox & ~fp_comp_mask, fn_vox & ~missed_mask
        part_masks = {"fp_fragment": fp_vox & fp_comp_mask, "fn_missed": fn_vox & missed_mask,
                      "boundary": (rest_fp & (dist_out <= 2)) | (rest_fn & (depth_in <= 2)),
                      "interior": (rest_fp & (dist_out > 2)) | (rest_fn & (depth_in > 2))}
        for key, mask in part_masks.items():
            value = int(mask.sum())
            scan[f"{region}_loss_{key}"] = value / denominator if denominator and gt.any() else float("nan")
            scan[f"{region}_slice_{key}"] = int(mask.sum(axis=(0, 1)).argmax()) if value else -1  # axial slice with most voxels
        # lesions: nnU-Net and ViT seeds
        vit_match = {s: match(vit[s][i], lesions) for s in SEEDS}
        for k, r in enumerate(m["lesions"]):
            row = {"case": case, "region": region, "lesion": r["lesion"], "volume": r["volume"], "size_bin": size_bin(r["volume"]),
                   "counted": r["volume"] > MIN_LESION, "nnunet_detected": r["detected"], "nnunet_dice": r["dice"]}
            for s in SEEDS:
                row[f"vit_s{s}_detected"], row[f"vit_s{s}_dice"] = vit_match[s]["lesions"][k]["detected"], vit_match[s]["lesions"][k]["dice"]
            lesion_rows.append(row)
        for s in SEEDS:
            scan[f"{region}_vit_s{s}_LW_Dice"] = lw_dice(vit_match[s])
            g, p = gt, vit[s][i]
            d = int(g.sum()) + int(p.sum())
            scan[f"{region}_vit_s{s}_Dice"] = float("nan") if d == 0 else 2 * int((g & p).sum()) / d
            scan[f"{region}_vit_s{s}_n_FP"] = len(vit_match[s]["fp"])
        # nnU-Net components with features
        vit_major = (vit[3][i].astype(np.uint8) + vit[4][i] + vit[5][i]) >= 2
        largest = int(np.argmax(m["comp_vol"][1:]) + 1) if len(m["comp_vol"]) > 1 else 0
        fp_set = set(m["fp"])
        for c, box in enumerate(ndi.find_objects(m["pred_cc"]), start=1):
            if box is None:
                continue
            comp = m["pred_cc"][box] == c
            probs, vprobs = p_nn[i][box][comp], p_vit[i][box][comp]
            comp_rows.append({"case": case, "region": region, "component": c, "volume": int(comp.sum()), "size_bin": size_bin(int(comp.sum())),
                              "is_fp": c in fp_set, "is_largest": c == largest, "n_components": len(m["comp_vol"]) - 1,
                              "nn_prob_mean": float(probs.mean()), "nn_prob_max": float(probs.max()),
                              "vit_prob_mean": float(vprobs.mean()), "vit_prob_max": float(vprobs.max()),
                              "vit_majority_overlap": float(vit_major[box][comp].mean()),
                              "gt_overlap_voxels": int(gt[box][comp].sum())})
        # calibration (brain voxels)
        p, y = p_nn[i][brain], gt[brain]
        index = np.minimum((p * CAL_BINS).astype(int), CAL_BINS - 1)
        calibration[i, :, 0] = np.bincount(index, minlength=CAL_BINS)
        calibration[i, :, 1] = np.bincount(index, weights=p, minlength=CAL_BINS)
        calibration[i, :, 2] = np.bincount(index, weights=y.astype(float), minlength=CAL_BINS)
    confusion = np.zeros((4, 4), np.int64)
    np.add.at(confusion, (classes(truth).ravel(), classes(nn).ravel()), 1)
    for a in range(4):
        for b in range(4):
            scan[f"conf_{CLASSES[a]}_as_{CLASSES[b]}"] = int(confusion[a, b])
    core_swap = ((classes(truth) == 3) & (classes(nn) == 2)) | ((classes(truth) == 2) & (classes(nn) == 3))  # ET <-> NCR
    scan["slice_ET_NCR_swap"] = int(core_swap.sum(axis=(0, 1)).argmax()) if core_swap.any() else -1
    return {"scan": scan, "lesions": lesion_rows, "components": comp_rows, "calibration": calibration}


def write(path: Path, rows: list[dict]):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    files = sorted(CACHE.glob("*.npz"))
    if len(files) != 204:
        raise SystemExit(f"expected 204 cached scans, found {len(files)}")
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(args.workers) as pool:
        results = pool.map(analyse, files, chunksize=1)
    official_lw = {(r["case_ID"], region): float(r[f"{region}_LW_Dice"])
                   for r in csv.DictReader((B24 / "nnunet_primary/lesionwise.csv").open()) for region in REGIONS}
    worst = max(abs(res["scan"][f"{region}_LW_Dice"] - official_lw[(res["scan"]["case"], region)]) for res in results for region in REGIONS)
    if worst > 1e-9:
        raise SystemExit(f"re-implemented lesion matching differs from the official B24 lesion-wise Dice (max {worst:.3e})")
    write(OUT / "per_scan.csv", [r["scan"] for r in results])
    write(OUT / "lesions.csv", [row for r in results for row in r["lesions"]])
    write(OUT / "components.csv", [row for r in results for row in r["components"]])
    np.savez(OUT / "calibration.npz", hist=np.sum([r["calibration"] for r in results], axis=0), regions=np.array(REGIONS))
    (OUT / "analyze_checks.json").write_text(json.dumps({"scans": len(results), "official_lesionwise_max_abs_diff": worst,
                                                          "test_scans_accessed": 0}, indent=2) + "\n")
    print(f"done: {len(results)} scans; matches official lesion-wise Dice (max diff {worst:.1e})")


if __name__ == "__main__":
    main()
