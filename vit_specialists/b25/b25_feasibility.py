"""B25 Part B feasibility (bratsmetrics env, CPU): is removing nnU-Net's false-positive components *learnable*, not just
reachable? Validation only, no training of any network, no test scan.

  micromamba run -n bratsmetrics python b25/b25_feasibility.py [--workers 30]

For every validation scan and region, nnU-Net components (26-connected) get features: volume, mean/max nnU-Net
probability, mean ViT probability (mean of seeds 3/4/5), fraction overlapped by the ViT seed-majority mask, largest or not.
Removal rules (the largest component of a region is never removed):
  oracle        remove exactly the official FP components (ceiling; uses the labels)
  ferreira      remove components below the BraTS 2023 winner's published thresholds WT 250 / TC 150 / ET 100 voxels
                (Ferreira et al., arXiv:2402.17317; fixed from the paper, nothing tuned here)
  size_cv       remove components below a size threshold chosen by 5-fold cross-validation over scans
  prob_cv       remove components whose mean nnU-Net probability is below a CV-chosen threshold
  vit_cv        remove components whose ViT-majority overlap is below a CV-chosen threshold
  logistic_cv   per-fold logistic regression (numpy, standardised features) predicting "official FP"; remove p > 0.5
CV: 5 folds over scans (fixed order: sorted case IDs, scan i -> fold i % 5). Thresholds / weights are fit on 4 folds and
applied to the 5th, so every reported scan is scored with a rule that never saw it. Per-scan lesion-wise Dice uses the
matching in b25_analyze.py (verified equal to the official code on all 204 scans); standard Dice is recomputed too.
Writes results/b25_diagnosis/tables/feasibility.json and feasibility_per_scan.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cc3d
import numpy as np
import scipy.ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b25_analyze import CACHE, REGIONS, SEEDS, gt_lesions, lw_dice, match, unpack  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/b25_diagnosis/tables"
FERREIRA = {"WT": 250, "TC": 150, "ET": 100}
GRIDS = {"size": [0, 10, 25, 50, 100, 150, 200, 300, 500, 1000],
         "prob": [0.0, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95],
         "vit": [0.0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5]}
FOLDS = 5


def dice(pred, gt):
    d = int(pred.sum()) + int(gt.sum())
    return float("nan") if d == 0 else 2.0 * int((pred & gt).sum()) / d


def scan_data(path: Path) -> dict:
    """Per region: GT lesions, component labels and features, and a scorer for any kept-component set."""
    entry = np.load(path)
    truth, nn = unpack(entry, "truth"), unpack(entry, "nnunet")
    vit = [unpack(entry, f"vit_s{s}") for s in SEEDS]
    p_nn, p_vit = entry["nnunet_prob"].astype(np.float32), entry["vit_prob_mean"].astype(np.float32)
    out = {"case": path.stem, "regions": {}}
    for i, region in enumerate(REGIONS):
        gt, pr = truth[i], nn[i]
        lesions = gt_lesions(gt)
        m = match(pr, lesions)
        cc, vol = m["pred_cc"], m["comp_vol"]
        major = (vit[0][i].astype(np.uint8) + vit[1][i] + vit[2][i]) >= 2
        largest = int(np.argmax(vol[1:]) + 1) if len(vol) > 1 else 0
        comps = []
        for c, box in enumerate(ndi.find_objects(cc), start=1):
            if box is None:
                continue
            mask = cc[box] == c
            comps.append({"id": c, "volume": int(vol[c]), "prob_mean": float(p_nn[i][box][mask].mean()),
                          "prob_max": float(p_nn[i][box][mask].max()), "vit_prob": float(p_vit[i][box][mask].mean()),
                          "vit_overlap": float(major[box][mask].mean()), "largest": c == largest, "fp": c in set(m["fp"])})
        out["regions"][region] = {"gt": gt, "lesions": lesions, "cc": cc, "comps": comps}
    return out


def evaluate(region_data: dict, removed: set) -> tuple[float, float]:
    keep = np.isin(region_data["cc"], [c["id"] for c in region_data["comps"] if c["id"] not in removed]) if region_data["comps"] else region_data["cc"] > 0
    # standard Dice only for scans with a non-empty reference (as in B24 / Part A); NaN otherwise
    return lw_dice(match(keep, region_data["lesions"])), dice(keep, region_data["gt"]) if region_data["gt"].any() else float("nan")


def features(c: dict) -> list[float]:
    return [np.log1p(c["volume"]), c["prob_mean"], c["prob_max"], c["vit_prob"], c["vit_overlap"]]


def per_scan(path: Path) -> dict:
    """All rule variants that do not need training data: oracle, ferreira, every grid value, and the component table."""
    data = scan_data(path)
    res = {"case": data["case"], "scores": {}, "components": {}}
    for region, rd in data["regions"].items():
        removable = [c for c in rd["comps"] if not c["largest"]]
        variants = {"none": set(), "oracle": {c["id"] for c in rd["comps"] if c["fp"]},
                    "ferreira": {c["id"] for c in removable if c["volume"] < FERREIRA[region]}}
        for t in GRIDS["size"]:
            variants[f"size_{t}"] = {c["id"] for c in removable if c["volume"] < t}
        for t in GRIDS["prob"]:
            variants[f"prob_{t}"] = {c["id"] for c in removable if c["prob_mean"] < t}
        for t in GRIDS["vit"]:
            variants[f"vit_{t}"] = {c["id"] for c in removable if c["vit_overlap"] < t}
        res["scores"][region] = {name: evaluate(rd, removed) for name, removed in variants.items()}
        res["components"][region] = [{**{k: v for k, v in c.items()}, "features": features(c)} for c in rd["comps"]]
    return res


def logistic(x: np.ndarray, y: np.ndarray, steps: int = 3000, lr: float = 0.1, l2: float = 1e-3):
    mu, sd = x.mean(0), x.std(0) + 1e-8
    z = (x - mu) / sd
    w, b = np.zeros(z.shape[1]), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(z @ w + b)))
        w -= lr * (z.T @ (p - y) / len(y) + l2 * w); b -= lr * float(np.mean(p - y))
    return lambda q: 1 / (1 + np.exp(-(((q - mu) / sd) @ w + b)))


def logistic_scores(args):
    path, region, removed = args
    data = scan_data(path)
    return path.stem, region, evaluate(data["regions"][region], removed)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--workers", type=int, default=30)
    args = parser.parse_args()
    files = sorted(CACHE.glob("*.npz"))
    if len(files) != 204:
        raise SystemExit("expected 204 cached scans")
    with Pool(args.workers) as pool:
        results = pool.map(per_scan, files, chunksize=1)
    fold = {r["case"]: i % FOLDS for i, r in enumerate(results)}
    summary, per_scan_rows = {}, {r["case"]: {"case": r["case"]} for r in results}
    logistic_jobs = []
    for region in REGIONS:
        S = {r["case"]: r["scores"][region] for r in results}
        rule = {}
        def mean(variant, cases, k=0):
            return float(np.mean([S[c][variant][k] for c in cases if np.isfinite(S[c][variant][k])]))
        cases = list(S)
        for fixed in ("none", "oracle", "ferreira"):
            rule[fixed] = {c: S[c][fixed] for c in cases}
        chosen = {}
        for family in ("size", "prob", "vit"):
            rule[f"{family}_cv"], chosen[family] = {}, []
            for f in range(FOLDS):
                train = [c for c in cases if fold[c] != f]; held = [c for c in cases if fold[c] == f]
                best = max(GRIDS[family], key=lambda t: (mean(f"{family}_{t}", train), -GRIDS[family].index(t)))
                chosen[family].append(best)
                for c in held:
                    rule[f"{family}_cv"][c] = S[c][f"{family}_{best}"]
        # logistic regression per fold on component features (largest components never removed)
        comps = {r["case"]: r["components"][region] for r in results}
        for f in range(FOLDS):
            train = [c for c in cases if fold[c] != f]
            X = np.array([k["features"] for c in train for k in comps[c] if not k["largest"]])
            y = np.array([float(k["fp"]) for c in train for k in comps[c] if not k["largest"]])
            if len(y) == 0 or y.min() == y.max():
                continue
            predict = logistic(X, y)
            for path in files:
                c = path.stem
                if fold[c] != f:
                    continue
                cand = [k for k in comps[c] if not k["largest"]]
                removed = {k["id"] for k, p in zip(cand, predict(np.array([k["features"] for k in cand]))) if p > 0.5} if cand else set()
                logistic_jobs.append((path, region, removed))
        summary[region] = {"chosen_thresholds_per_fold": chosen, "rule": rule}
    with Pool(args.workers) as pool:
        for case, region, score in pool.imap_unordered(logistic_scores, logistic_jobs, chunksize=1):
            summary[region]["rule"].setdefault("logistic_cv", {})[case] = score
    out = {}
    for region in REGIONS:
        rules = summary[region]["rule"]
        for c in rules["none"]:
            rules.setdefault("logistic_cv", {}).setdefault(c, rules["none"][c])  # folds without a fit keep everything
        base_lw = float(np.mean([v[0] for v in rules["none"].values()]))
        base_sd = float(np.nanmean([v[1] for v in rules["none"].values()]))
        out[region] = {"chosen_thresholds_per_fold": summary[region]["chosen_thresholds_per_fold"]}
        for name, scores in rules.items():
            lw = float(np.mean([v[0] for v in scores.values()])); sd = float(np.nanmean([v[1] for v in scores.values()]))
            out[region][name] = {"LW_Dice": lw, "delta_LW": lw - base_lw, "standard_Dice": sd, "delta_standard": sd - base_sd}
            for c, v in scores.items():
                per_scan_rows[c][f"{region}_{name}_LW"] = v[0]; per_scan_rows[c][f"{region}_{name}_std"] = v[1]
    out["note"] = ("standard Dice = mean over scans with a non-empty reference (as B24); lesion-wise = official "
                   "per-scan rule, mean over all 204 scans")
    (OUT / "feasibility.json").write_text(json.dumps(out, indent=1) + "\n")
    rows = list(per_scan_rows.values())
    with open(OUT / "feasibility_per_scan.csv", "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for region in REGIONS:
        print(region, {k: (round(v["delta_LW"], 4), round(v["delta_standard"], 4)) for k, v in out[region].items() if isinstance(v, dict) and "delta_LW" in v})
        print("  chosen", out[region]["chosen_thresholds_per_fold"])


if __name__ == "__main__":
    main()
