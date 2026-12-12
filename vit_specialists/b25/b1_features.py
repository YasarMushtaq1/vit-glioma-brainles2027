"""B25/B1 §4 features (bratsmetrics env, CPU): one row per 26-connected component of each region of the base prediction.
Validation only.

  micromamba run -n bratsmetrics python b25/b1_features.py [--workers 32]

Inputs: results/b25_diagnosis/cache/<case>.npz (B25: truth, nnU-Net primary masks and probabilities, ViT seed masks and
mean probability; all in our evaluator space) and results/b25_b1/folds_val/<case>.npz (5-fold mean, std, fold masks).
Base = nnU-Net primary (R0). Labels: is_fp = the component matches no ground-truth lesion under the official BraTS 2023
GLI matching (b25_analyze: gt_lesions + the same matching, extended to return each lesion's matching components);
lesion_dice = mean official lesion Dice of the counted (> 50 voxels) lesions the component matches (addendum 03, item 1).
Feature groups (pre-declaration §4; details addendum 03):
  S  log_volume, rank (1 = largest), dist_largest_mm, inside_wt
  N  base_prob_mean, base_prob_max
  F  fold_prob_mean, fold_overlap (0-5), fold_std_mean
  V  vit_prob_mean, vit_majority_cover, vit_seed_overlap (0-3)
Check: this matching reproduces the official per-scan lesion-wise Dice of the B24 nnunet_primary row (1e-9) on every scan
and region, or the run aborts.
Writes results/b25_b1/val/components.csv and scans.csv (per scan and region: counted lesions, counted lesions missed).

--base resencl (R9, pre-declaration §6): the same features for the components of the ResEnc L base instead
(results/b25_b1/resencl_val/<case>.npz: ResEnc L region probabilities and nnU-Net-decoded masks, b1_resencl_val.py); the
check is against the official lesion-wise Dice of the R8 row (rows/R8_resencl/lesionwise.csv). Output: results/b25_b1/val_resencl/.
--out DIR writes elsewhere (used to re-check that the default mode still reproduces run 1).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import cc3d
import numpy as np
import scipy.ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b25_analyze import DILATION, MIN_LESION, REGIONS, SEEDS, STRUCT, gt_lesions, unpack  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "results/b25_diagnosis/cache"
FOLDS = ROOT / "results/b25_b1/folds_val"
OUT = ROOT / "results/b25_b1/val"
B24 = ROOT / "results/baselines/b24_val"


def match_hits(pred: np.ndarray, lesions: np.ndarray) -> dict:
    """b25_analyze.match, also returning the matching components of every lesion."""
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
        rows.append({"volume": volume, "detected": bool(len(hits)), "dice": 2.0 * inter / (int(comp_vol[hits].sum()) + volume),
                     "hits": [int(h) for h in hits]})
    fp = [c for c in range(1, len(comp_vol)) if c not in tp_comps]
    return {"lesions": rows, "fp": fp, "pred_cc": pred_cc, "comp_vol": comp_vol}


def lw_dice(m: dict) -> float:
    kept = [r["dice"] for r in m["lesions"] if r["volume"] > MIN_LESION]
    denominator = len(kept) + len(m["fp"])
    return 1.0 if denominator == 0 else float(np.sum(kept)) / denominator


BASE = "nnunet"
RESENCL = ROOT / "results/b25_b1/resencl_val"


def analyse(case: str) -> dict:
    entry, folds = np.load(CACHE / f"{case}.npz"), np.load(FOLDS / f"{case}.npz")
    if [int(f) for f in folds["folds"]] != [0, 1, 2, 3, 4] or "mean" not in folds:
        raise RuntimeError(f"{case}: fold maps not finalized")
    truth, base = unpack(entry, "truth"), unpack(entry, "nnunet")
    p_base, p_vit = entry["nnunet_prob"].astype(np.float32), entry["vit_prob_mean"].astype(np.float32)
    if BASE == "resencl":
        other = np.load(RESENCL / f"{case}.npz")
        base, p_base = unpack(other, "mask"), other["prob"].astype(np.float32)
        if base.shape != truth.shape:
            raise RuntimeError(f"{case}: ResEnc L masks {base.shape} vs truth {truth.shape}")
    vit = [unpack(entry, f"vit_s{s}") for s in SEEDS]
    p_fold, s_fold = folds["mean"].astype(np.float32), folds["std"].astype(np.float32)
    fold_masks = [unpack(folds, f"mask_f{f}") for f in range(5)]
    comps, scans = [], []
    for i, region in enumerate(REGIONS):
        m = match_hits(base[i], gt_lesions(truth[i]))
        cc, vol = m["pred_cc"], m["comp_vol"]
        lesion_dice = {}
        for r in m["lesions"]:
            if r["volume"] > MIN_LESION:
                for h in r["hits"]:
                    lesion_dice.setdefault(h, []).append(r["dice"])
        scans.append({"case": case, "region": region, "lw_dice_base": lw_dice(m),
                      "n_counted": sum(r["volume"] > MIN_LESION for r in m["lesions"]),
                      "n_missed_counted": sum(r["volume"] > MIN_LESION and not r["detected"] for r in m["lesions"]),
                      "n_components": len(vol) - 1, "n_fp": len(m["fp"])})
        if len(vol) <= 1:
            continue
        ids = np.arange(1, len(vol))
        order = ids[np.lexsort((ids, -vol[1:]))]  # by volume, descending; ties by id
        rank = {int(c): k + 1 for k, c in enumerate(order)}
        largest = int(order[0])
        dist = ndi.distance_transform_edt(cc != largest)
        major = (vit[0][i].astype(np.uint8) + vit[1][i] + vit[2][i]) >= 2
        fp = set(m["fp"])
        for c, box in enumerate(ndi.find_objects(cc), start=1):
            if box is None:
                continue
            mask = cc[box] == c
            centroid = tuple(int(round(v)) for v in (np.argwhere(mask).mean(0) + [s.start for s in box]))
            comps.append({
                "case": case, "patient": case.split("-")[2], "region": region, "component": c, "volume": int(vol[c]),
                "is_largest": c == largest, "is_fp": c in fp,
                "lesion_dice": float(np.mean(lesion_dice[c])) if c in lesion_dice else float("nan"),
                "log_volume": float(np.log1p(vol[c])), "rank": rank[c], "dist_largest_mm": 0.0 if c == largest else float(dist[centroid]),
                "inside_wt": float(base[2][box][mask].mean()),
                "base_prob_mean": float(p_base[i][box][mask].mean()), "base_prob_max": float(p_base[i][box][mask].max()),
                "fold_prob_mean": float(p_fold[i][box][mask].mean()),
                "fold_overlap": int(sum(bool(fm[i][box][mask].any()) for fm in fold_masks)),
                "fold_std_mean": float(s_fold[i][box][mask].mean()),
                "vit_prob_mean": float(p_vit[i][box][mask].mean()), "vit_majority_cover": float(major[box][mask].mean()),
                "vit_seed_overlap": int(sum(bool(v[i][box][mask].any()) for v in vit))})
    return {"components": comps, "scans": scans}


def write(path: Path, rows: list[dict]):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def main():
    global BASE
    parser = argparse.ArgumentParser(); parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--base", choices=("nnunet", "resencl"), default="nnunet"); parser.add_argument("--out")
    args = parser.parse_args()
    BASE = args.base
    out = Path(args.out) if args.out else (OUT if BASE == "nnunet" else ROOT / "results/b25_b1/val_resencl")
    reference = B24 / "nnunet_primary/lesionwise.csv" if BASE == "nnunet" else OUT / "rows/R8_resencl/lesionwise.csv"
    ids = sorted((ROOT / "baselines/splits/val_ids.txt").read_text().split())
    if len(ids) != 204:
        raise SystemExit("expected 204 validation ids")
    with get_context("fork").Pool(args.workers) as pool:  # fork: workers inherit BASE
        results = pool.map(analyse, ids, chunksize=1)
    scans = [s for r in results for s in r["scans"]]
    official = {(r["case_ID"], region): float(r[f"{region}_LW_Dice"])
                for r in csv.DictReader(reference.open()) for region in REGIONS}
    worst = max(abs(s["lw_dice_base"] - official[(s["case"], s["region"])]) for s in scans)
    if worst > 1e-9:
        raise SystemExit(f"matching differs from the official lesion-wise Dice of {reference} (max {worst:.3e})")
    out.mkdir(parents=True, exist_ok=True)
    write(out / "components.csv", [c for r in results for c in r["components"]])
    write(out / "scans.csv", scans)
    (out / "features_checks.json").write_text(json.dumps({
        "base": BASE, "scans": len(ids), "components": sum(len(r["components"]) for r in results),
        "official_lesionwise_max_abs_diff": worst, "test_scans_accessed": 0}, indent=2) + "\n")
    print(f"done: {sum(len(r['components']) for r in results)} components; official LW max diff {worst:.1e}", flush=True)


if __name__ == "__main__":
    main()
