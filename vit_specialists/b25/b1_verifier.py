"""B25/B1 §4-§6 verifier and decisions (b16 env: numpy + scikit-learn, CPU). Validation only, out-of-fold.

  python b25/b1_verifier.py --scheme patient|scan_mod5

Input: results/b25_b1/val/components.csv and scans.csv (b1_features.py). Folds (addendum 03): `patient` (primary) =
sorted unique patient IDs, patient k -> fold k mod 5; `scan_mod5` (pre-declared, sensitivity) = sorted case IDs, scan
i -> fold i mod 5. For each outer fold and region, on the other 4 folds only:
  - L2 logistic regression (standardised features, balanced class weights, lbfgs) predicting "component is an official
    false positive"; C from {0.01, 0.1, 1, 10} by inner CV over the same 4 folds on log-loss; one model per feature set
    S+N+F+V (R4, R7), S+N+F (R5), S+N+V (R6);
  - d_hat: mean lesion Dice of true-positive components per size bin (<50, 50-200, 200-1000, >1000 voxels; empty bin ->
    region mean); m_hat: mean number of missed counted lesions per scan.
Decisions on the held-out fold:
  R1  remove components < WT 250 / TC 150 / ET 100 voxels; the largest is kept (all regions)
  R2  remove components overlapped by < 3 of 5 fold masks; the largest is kept for TC/WT
  R4-R6  §5 rule: greedy removal of the smallest (1-q)d/q while it is below the current E[LW], then compared with
      removing everything (ET: E = prod q; TC/WT: keep only the largest); the higher E is kept
  R7  remove eligible components with q > 0.5
Eligible (R4-R7): every ET component; TC/WT: all but the largest.
Writes results/b25_b1/val/<scheme>/decisions.json ({row: {case: {region: [removed component ids]}}}), oof_q.csv,
verifier_log.json (chosen C per fold/region/set, fit time), and with --scheme patient also refit_all204.json (models fit on
all 204 scans; provisional, not the freeze).

--base resencl (R9, pre-declaration §6: "S+N+F+V refit on ResEnc L components"): input and output in
results/b25_b1/val_resencl/ (b1_features.py --base resencl); only the S+N+F+V set is fit and only the R9 decision (§5
rule) is written; patient scheme only (addendum 03 primary).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / "results/b25_b1/val"
REGIONS = ("ET", "TC", "WT")
GRID = (0.01, 0.1, 1.0, 10.0)
FERREIRA = {"WT": 250, "TC": 150, "ET": 100}
BINS = ((0, 50), (50, 200), (200, 1000), (1000, 10 ** 12))
S = ["log_volume", "rank", "dist_largest_mm", "inside_wt"]
N = ["base_prob_mean", "base_prob_max"]
F = ["fold_prob_mean", "fold_overlap", "fold_std_mean"]
V = ["vit_prob_mean", "vit_majority_cover", "vit_seed_overlap"]
SETS = {"SNFV": S + N + F + V, "SNF": S + N + F, "SNV": S + N + V}
ROW_SET = {"R4": "SNFV", "R5": "SNF", "R6": "SNV"}


def features(names: list[str], region: str) -> list[str]:
    return [n for n in names if not (region == "WT" and n == "inside_wt")]  # inside_wt is defined for ET/TC only


def size_bin(volume: int) -> int:
    return next(k for k, (lo, hi) in enumerate(BINS) if lo <= volume < hi)


def folds_of(ids: list[str], scheme: str) -> dict:
    if scheme == "scan_mod5":
        return {c: k % 5 for k, c in enumerate(sorted(ids))}
    patients = sorted({c.split("-")[2] for c in ids})
    fold = {p: k % 5 for k, p in enumerate(patients)}
    return {c: fold[c.split("-")[2]] for c in ids}


def model(c: float):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=10000))


def fit(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> tuple:
    """Choose C by inner CV over the given fold labels on log-loss, then fit on all rows given."""
    if len(set(y)) < 2:
        return ("constant", float(y.mean()) if len(y) else 0.5), None
    losses = {}
    for c in GRID:
        total, count = 0.0, 0
        for g in sorted(set(groups)):
            train, test = groups != g, groups == g
            if test.sum() == 0 or len(set(y[train])) < 2:
                continue
            p = model(c).fit(X[train], y[train]).predict_proba(X[test])[:, 1]
            total += log_loss(y[test], p, labels=[0, 1]) * test.sum(); count += test.sum()
        losses[c] = total / count
    best = min(GRID, key=lambda c: (losses[c], c))
    return ("logistic", model(best).fit(X, y)), {"C": best, "inner_log_loss": losses}


def predict(fitted, X: np.ndarray) -> np.ndarray:
    kind, obj = fitted
    return np.full(len(X), obj) if kind == "constant" else obj.predict_proba(X)[:, 1]


def tables(comps: list[dict], scans: list[dict], region: str) -> tuple[list[float], float]:
    tp = [c for c in comps if c["region"] == region and not c["is_fp"] and not math.isnan(c["lesion_dice"])]
    overall = float(np.mean([c["lesion_dice"] for c in tp])) if tp else 0.0
    d_hat = []
    for k in range(len(BINS)):
        values = [c["lesion_dice"] for c in tp if size_bin(c["volume"]) == k]
        d_hat.append(float(np.mean(values)) if values else overall)
    m_hat = float(np.mean([s["n_missed_counted"] for s in scans if s["region"] == region]))
    return d_hat, m_hat


def expected(kept: list[dict], everything: list[dict], m_hat: float) -> float:
    numerator = sum((1 - c["q"]) * c["d"] for c in kept)
    denominator = sum(c["q"] for c in kept) + sum((1 - c["q"]) * (c["volume"] > 50) for c in everything) + m_hat
    return 1.0 if denominator == 0 else numerator / denominator


def rule(comps: list[dict], region: str, m_hat: float) -> list[int]:
    """Pre-declared §5 decision for one scan and region; returns removed component ids."""
    if not comps:
        return []
    eligible = {c["component"] for c in comps if region == "ET" or not c["is_largest"]}
    kept = list(comps)
    while True:
        current = expected(kept, comps, m_hat)
        candidates = [c for c in kept if c["component"] in eligible and c["q"] > 0]
        if not candidates:
            break
        j = min(candidates, key=lambda c: ((1 - c["q"]) * c["d"] / c["q"], c["component"]))
        if (1 - j["q"]) * j["d"] / j["q"] < current:
            kept = [c for c in kept if c is not j]
        else:
            break
    greedy = expected(kept, comps, m_hat)
    if region == "ET":
        alternative, alt_kept = float(np.prod([c["q"] for c in comps])), []
    else:
        alt_kept = [c for c in comps if c["is_largest"]]
        alternative = expected(alt_kept, comps, m_hat)
    final = alt_kept if alternative > greedy else kept
    keep_ids = {c["component"] for c in final}
    return sorted(c["component"] for c in comps if c["component"] not in keep_ids)


def load():
    comps = list(csv.DictReader((VAL / "components.csv").open()))
    for c in comps:
        c["component"], c["volume"] = int(c["component"]), int(c["volume"])
        c["is_largest"], c["is_fp"] = c["is_largest"] == "True", c["is_fp"] == "True"
        c["lesion_dice"] = float(c["lesion_dice"])
        for name in S + N + F + V:
            c[name] = float(c[name])
    scans = list(csv.DictReader((VAL / "scans.csv").open()))
    for s in scans:
        s["n_missed_counted"] = int(s["n_missed_counted"])
    return comps, scans


def main():
    global VAL, SETS, ROW_SET
    parser = argparse.ArgumentParser(); parser.add_argument("--scheme", choices=("patient", "scan_mod5"), required=True)
    parser.add_argument("--base", choices=("nnunet", "resencl"), default="nnunet")
    args = parser.parse_args()
    resencl = args.base == "resencl"
    if resencl:
        if args.scheme != "patient":
            raise SystemExit("R9 uses the patient scheme only")
        VAL, SETS, ROW_SET = ROOT / "results/b25_b1/val_resencl", {"SNFV": SETS["SNFV"]}, {"R9": "SNFV"}
    warnings.filterwarnings("error", category=UserWarning)  # e.g. non-convergence is an error, not a silent result
    ids = sorted((ROOT / "baselines/splits/val_ids.txt").read_text().split())
    comps, scans = load()
    fold = folds_of(ids, args.scheme)
    for c in comps:
        c["fold"] = fold[c["case"]]
    out = VAL / args.scheme; out.mkdir(parents=True, exist_ok=True)
    decisions = {row: {case: {r: [] for r in REGIONS} for case in ids}
                 for row in (("R9",) if resencl else ("R1", "R2", "R4", "R5", "R6", "R7"))}
    log, oof, start = [], [], time.perf_counter()
    for c in ([] if resencl else comps):  # rule rows (nothing fit)
        if c["volume"] < FERREIRA[c["region"]] and not c["is_largest"]:
            decisions["R1"][c["case"]][c["region"]].append(c["component"])
        if c["fold_overlap"] < 3 and not (c["region"] in ("TC", "WT") and c["is_largest"]):
            decisions["R2"][c["case"]][c["region"]].append(c["component"])
    for k in range(5):
        train_scans = [s for s in scans if fold[s["case"]] != k]
        for region in REGIONS:
            train = [c for c in comps if c["region"] == region and c["fold"] != k]
            test = [c for c in comps if c["region"] == region and c["fold"] == k]
            d_hat, m_hat = tables(train, train_scans, region)
            q = {}
            for set_name, names in SETS.items():
                cols = features(names, region)
                X = np.array([[c[n] for n in cols] for c in train]); y = np.array([int(c["is_fp"]) for c in train])
                fitted, info = fit(X, y, np.array([c["fold"] for c in train]))
                q[set_name] = predict(fitted, np.array([[c[n] for n in cols] for c in test])) if test else np.array([])
                log.append({"fold": k, "region": region, "set": set_name, "train_components": len(train),
                            "train_fp": int(y.sum()), **(info or {"constant": True})})
            by_case = {}
            for idx, c in enumerate(test):
                by_case.setdefault(c["case"], []).append(idx)
                oof.append({"case": c["case"], "region": region, "component": c["component"], "fold": k, "is_fp": c["is_fp"],
                            **{f"q_{s}": float(q[s][idx]) for s in SETS}})
            for case, idxs in by_case.items():
                for row, set_name in ROW_SET.items():
                    items = [{**test[i], "q": float(q[set_name][i]), "d": d_hat[size_bin(test[i]["volume"])]} for i in idxs]
                    decisions[row][case][region] = rule(items, region, m_hat)
                for i in ([] if resencl else idxs):
                    eligible = region == "ET" or not test[i]["is_largest"]
                    if eligible and q["SNFV"][i] > 0.5:
                        decisions["R7"][case][region].append(test[i]["component"])
    fit_seconds = time.perf_counter() - start
    (out / "decisions.json").write_text(json.dumps(decisions) + "\n")
    with open(out / "oof_q.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(oof[0])); writer.writeheader(); writer.writerows(oof)
    (out / "verifier_log.json").write_text(json.dumps({"scheme": args.scheme, "fits": log, "fit_seconds_total": fit_seconds,
                                                       "test_scans_accessed": 0}, indent=1) + "\n")
    if args.scheme == "patient":
        groups = {c: fold[c] for c in ids}
        refit = {}
        for region in REGIONS:
            rows = [c for c in comps if c["region"] == region]
            d_hat, m_hat = tables(rows, scans, region)
            refit[region] = {"d_hat": d_hat, "m_hat": m_hat}
            for set_name, names in SETS.items():
                cols = features(names, region)
                X = np.array([[c[n] for n in cols] for c in rows]); y = np.array([int(c["is_fp"]) for c in rows])
                (kind, obj), info = fit(X, y, np.array([groups[c["case"]] for c in rows]))
                entry = {"features": cols, **(info or {})}
                if kind == "logistic":
                    scaler, lr = obj.steps[0][1], obj.steps[1][1]
                    entry.update({"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                                  "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])})
                refit[region][set_name] = entry
        (out / "refit_all204.json").write_text(json.dumps({"status": "provisional (not the §8 freeze)", **refit}, indent=1) + "\n")
    print(json.dumps({row: sum(len(v) for case in d.values() for v in case.values()) for row, d in decisions.items()}),
          f"fit {fit_seconds:.0f} s", flush=True)


if __name__ == "__main__":
    main()
