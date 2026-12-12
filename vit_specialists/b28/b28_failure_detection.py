"""B28: scan-level failure detection on validation (b16 env, CPU). Pre-declaration:
results/b28_failure_detection/predeclaration.md (hashed before this code was run).

  python b28/b28_failure_detection.py [--workers 16] [--resamples 10000]

Deployed model = nnU-Net primary (B24 primary row). Risk per scan and region = 1 - Dice(nnU-Net primary, truth), on scans
with a non-empty reference (checked against the B24 per-scan Dice, 1e-6). Detectors (confidence, higher = more confident):
  D1   mean pairwise Dice among the 5 Dataset250 fold masks (10 pairs; Zenk et al. 2025 baseline)
  D2   mean over ViT seeds 3/4/5 of Dice(nnU-Net primary, ViT seed)
  D3   (D1 + D2) / 2
  D1b  mean over folds of Dice(nnU-Net primary, fold k)   (secondary, no claim)
Pairwise Dice = 1 when both masks are empty. Metrics: AURC (primary; ties -> tie-group mean risk), E-AURC, AUROC for
Dice < 0.80 and < 0.90; secondary target = official lesion-wise Dice of nnU-Net primary. Patient-grouped bootstrap
(10,000, default_rng(28)), percentile 95% CIs; claim D2 < D1 in AURC per region, two-sided bootstrap p, Holm over 3.
Validation only; no test scan is read.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "results/b25_diagnosis/cache"
FOLDS_DIR = ROOT / "results/b25_b1/folds_val"
B24 = ROOT / "results/baselines/b24_val/nnunet_primary"
OUT = ROOT / "results/b28_failure_detection"
REGIONS = ("ET", "TC", "WT")
SEEDS = (3, 4, 5)
FOLDS = (0, 1, 2, 3, 4)
DETECTORS = ("D1", "D2", "D3", "D1b")
THRESHOLDS = (0.80, 0.90)
RNG_SEED = 28


def unpack(entry, key: str) -> np.ndarray:
    shape = tuple(int(s) for s in entry[f"{key}__shape"])
    return np.unpackbits(entry[f"{key}__bits"], count=int(np.prod(shape))).reshape(shape).astype(bool)


def pair_dice(a: np.ndarray, b: np.ndarray) -> float:
    sa, sb = int(a.sum()), int(b.sum())
    return 1.0 if sa + sb == 0 else 2.0 * int((a & b).sum()) / (sa + sb)


def scan(case: str) -> dict:
    entry, folds = np.load(CACHE / f"{case}.npz"), np.load(FOLDS_DIR / f"{case}.npz")
    truth, base = unpack(entry, "truth"), unpack(entry, "nnunet")
    vit = [unpack(entry, f"vit_s{s}") for s in SEEDS]
    fold = [unpack(folds, f"mask_f{f}") for f in FOLDS]
    for m in vit + fold:
        if m.shape != base.shape:
            raise RuntimeError(f"{case}: mask shape {m.shape} != {base.shape}")
    row = {"case": case, "patient": case.split("-")[2]}
    for i, r in enumerate(REGIONS):
        ref, pred = truth[i], base[i]
        row[f"{r}_ref_voxels"] = int(ref.sum())
        row[f"{r}_dice"] = pair_dice(pred, ref) if ref.any() else float("nan")
        d1 = [pair_dice(fold[a][i], fold[b][i]) for a, b in combinations(range(len(FOLDS)), 2)]
        d2 = [pair_dice(pred, v[i]) for v in vit]
        d1b = [pair_dice(pred, f[i]) for f in fold]
        row[f"{r}_D1"], row[f"{r}_D2"], row[f"{r}_D1b"] = float(np.mean(d1)), float(np.mean(d2)), float(np.mean(d1b))
        row[f"{r}_D3"] = (row[f"{r}_D1"] + row[f"{r}_D2"]) / 2.0
    return row


def aurc(conf: np.ndarray, risk: np.ndarray) -> float:
    """Mean selective risk over coverages k/n, most confident first; tied scans get their tie group's mean risk."""
    order = np.argsort(-conf, kind="stable")
    c, r = conf[order], risk[order].astype(float)
    _, start, counts = np.unique(-c, return_index=True, return_counts=True)
    group = np.repeat(np.arange(len(start)), counts)
    sums = np.bincount(group, weights=r)
    r = (sums / counts)[group]
    return float(np.mean(np.cumsum(r) / np.arange(1, len(r) + 1)))


def optimal_aurc(risk: np.ndarray) -> float:
    r = np.sort(risk.astype(float))
    return float(np.mean(np.cumsum(r) / np.arange(1, len(r) + 1)))


def auroc(conf: np.ndarray, failure: np.ndarray) -> float:
    """P(score of a failure > score of a non-failure), score = -confidence; ties count 1/2."""
    pos, neg = int(failure.sum()), int((~failure).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = rankdata(-conf)
    return float((ranks[failure].sum() - pos * (pos + 1) / 2) / (pos * neg))


def metrics(data: dict, idx: np.ndarray) -> dict:
    """All metrics on one (re)sample; idx = row indices into the per-region arrays."""
    out = {}
    for r in REGIONS:
        d = data[r]; sub = idx[d["sel"][idx]]  # resampled scans with a non-empty reference
        risk, dice = d["risk"][sub], d["dice"][sub]
        out[f"{r}/optimal"] = optimal_aurc(risk); out[f"{r}/random"] = float(risk.mean())
        lw_risk = data["lw"][r][idx]
        for k in DETECTORS:
            conf = d[k][sub]
            out[f"{r}/{k}/AURC"] = aurc(conf, risk)
            out[f"{r}/{k}/E-AURC"] = out[f"{r}/{k}/AURC"] - out[f"{r}/optimal"]
            for t in THRESHOLDS:
                out[f"{r}/{k}/AUROC@{t:.2f}"] = auroc(conf, dice < t)
            out[f"{r}/{k}/AURC_lesionwise"] = aurc(data["all"][r][k][idx], lw_risk)
        out[f"{r}/optimal_lesionwise"] = optimal_aurc(lw_risk)
        for a, b in (("D2", "D1"), ("D3", "D1"), ("D3", "D2"), ("D1b", "D1")):
            out[f"{r}/delta_AURC/{a}-{b}"] = out[f"{r}/{a}/AURC"] - out[f"{r}/{b}/AURC"]
            out[f"{r}/delta_AURC_lesionwise/{a}-{b}"] = out[f"{r}/{a}/AURC_lesionwise"] - out[f"{r}/{b}/AURC_lesionwise"]
            for t in THRESHOLDS:
                out[f"{r}/delta_AUROC@{t:.2f}/{a}-{b}"] = out[f"{r}/{a}/AUROC@{t:.2f}"] - out[f"{r}/{b}/AUROC@{t:.2f}"]
    return out


def holm(p: list[float]) -> list[float]:
    order = np.argsort(p); m = len(p); adj = [0.0] * m; running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i])); adj[i] = running
    return adj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16); parser.add_argument("--resamples", type=int, default=10000)
    args = parser.parse_args()
    t0 = time.time()
    ids = sorted((ROOT / "baselines/splits/val_ids.txt").read_text().split())
    if len(ids) != 204:
        raise SystemExit(f"{len(ids)} validation ids")
    with Pool(args.workers) as pool:
        rows = pool.map(scan, ids, chunksize=2)
    # Check: risk reproduces the B24 per-scan Dice of nnU-Net primary.
    b24 = {r["case"]: r for r in csv.DictReader((B24 / "per_scan.csv").open())}
    lw = {r["case_ID"]: r for r in csv.DictReader((B24 / "lesionwise.csv").open())}
    worst = 0.0
    for row in rows:
        for r in REGIONS:
            ours, ref = row[f"{r}_dice"], float(b24[row["case"]][f"{r}_Dice"])
            if np.isnan(ours):
                continue  # empty reference: excluded from the standard-Dice target, as in every B24 mean
            worst = max(worst, abs(ours - ref))
    if worst > 1e-6:
        raise SystemExit(f"nnU-Net primary Dice does not reproduce B24 per_scan.csv (max diff {worst:.3e})")
    OUT.mkdir(parents=True, exist_ok=True)
    for row in rows:
        for r in REGIONS:
            row[f"{r}_LW_Dice"] = float(lw[row["case"]][f"{r}_LW_Dice"])
    with open(OUT / "per_scan.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

    n = len(rows)
    data = {"lw": {}, "all": {}}
    for r in REGIONS:
        dice = np.array([row[f"{r}_dice"] for row in rows])
        data[r] = {"sel": ~np.isnan(dice), "dice": dice, "risk": 1.0 - dice, **{k: np.array([row[f"{r}_{k}"] for row in rows])
                                                                              for k in DETECTORS}}
        data["lw"][r] = 1.0 - np.array([row[f"{r}_LW_Dice"] for row in rows])
        data["all"][r] = {k: data[r][k] for k in DETECTORS}
    point = metrics(data, np.arange(n))

    patients = sorted({row["patient"] for row in rows})
    by_patient = {p: np.array([i for i, row in enumerate(rows) if row["patient"] == p]) for p in patients}
    rng = np.random.default_rng(RNG_SEED)
    boots = {k: [] for k in point}
    for _ in range(args.resamples):
        drawn = rng.integers(0, len(patients), len(patients))
        idx = np.concatenate([by_patient[patients[j]] for j in drawn])
        m = metrics(data, idx)
        for k in point:
            boots[k].append(m[k])
    ci = {}
    for k, v in boots.items():
        v = np.array(v, dtype=float); ok = v[~np.isnan(v)]
        ci[k] = {"estimate": point[k], "ci95": [float(np.percentile(ok, 2.5)), float(np.percentile(ok, 97.5))] if len(ok) else None,
                 "resamples_nan": int(np.isnan(v).sum())}

    tests = []
    for r in REGIONS:
        v = np.array(boots[f"{r}/delta_AURC/D2-D1"])
        p = min(1.0, 2 * min(int((v >= 0).sum()) + 1, int((v <= 0).sum()) + 1) / (len(v) + 1))
        tests.append({"region": r, "delta_AURC_D2_minus_D1": point[f"{r}/delta_AURC/D2-D1"],
                      "ci95": ci[f"{r}/delta_AURC/D2-D1"]["ci95"], "p_bootstrap": p})
    for t, a in zip(tests, holm([t["p_bootstrap"] for t in tests])):
        t["p_holm"] = a; t["claim_holds"] = bool(t["delta_AURC_D2_minus_D1"] < 0 and a < 0.05)
    counts = {r: {"scans_scored": int(data[r]["sel"].sum()), **{f"failures_dice<{t:.2f}": int((data[r]["dice"][data[r]["sel"]] < t).sum())
                                                                 for t in THRESHOLDS}} for r in REGIONS}
    result = {"status": "B28, validation only, pre-declared (predeclaration.md); no test scan read",
              "scans": n, "patients": len(patients), "resamples": args.resamples, "rng_seed": RNG_SEED,
              "check_b24_dice_max_abs_diff": worst, "counts": counts,
              "unstable_auroc_0.80": [r for r in REGIONS if counts[r]["failures_dice<0.80"] < 10],
              "claim_D2_beats_D1": tests, "claim_supported_regions": sum(t["claim_holds"] for t in tests),
              "metrics": ci, "seconds": time.time() - t0, "test_scans_accessed": 0}
    (OUT / "b28_results.json").write_text(json.dumps(result, indent=2) + "\n")

    def f(k, d=4):
        c = ci[k]; lo, hi = c["ci95"] or (float("nan"), float("nan"))
        return f"{c['estimate']:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"
    lines = ["# B28 results (validation, pre-declared; patient-grouped bootstrap 95% CIs)", "",
             "| Region | Scans | Fail <0.80 | Fail <0.90 | Random | Optimal |", "|---|---|---|---|---|---|"]
    lines += [f"| {r} | {counts[r]['scans_scored']} | {counts[r]['failures_dice<0.80']} | {counts[r]['failures_dice<0.90']} | "
              f"{point[f'{r}/random']:.4f} | {point[f'{r}/optimal']:.4f} |" for r in REGIONS]
    lines += ["", "| Region | Detector | AURC | E-AURC | AUROC (<0.80) | AUROC (<0.90) | AURC (lesion-wise) |", "|---|---|---|---|---|---|---|"]
    for r in REGIONS:
        for k in DETECTORS:
            lines.append(f"| {r} | {k} | {f(f'{r}/{k}/AURC')} | {f(f'{r}/{k}/E-AURC')} | {f(f'{r}/{k}/AUROC@0.80', 3)} | "
                         f"{f(f'{r}/{k}/AUROC@0.90', 3)} | {f(f'{r}/{k}/AURC_lesionwise')} |")
    lines += ["", "**Primary claim: D2 beats D1 (AURC, lower is better).**", "",
              "| Region | ΔAURC (D2 − D1) | 95% CI | p (bootstrap) | p (Holm) | Holds |", "|---|---|---|---|---|---|"]
    lines += [f"| {t['region']} | {t['delta_AURC_D2_minus_D1']:+.4f} | [{t['ci95'][0]:+.4f}, {t['ci95'][1]:+.4f}] | "
              f"{t['p_bootstrap']:.4f} | {t['p_holm']:.4f} | {'yes' if t['claim_holds'] else 'no'} |" for t in tests]
    lines += ["", f"Supported in {result['claim_supported_regions']} of 3 regions.", "",
              "Secondary (descriptive, no tests): ΔAURC with 95% CI", "", "| Region | D3 − D1 | D3 − D2 | D1b − D1 |", "|---|---|---|---|"]
    lines += [f"| {r} | {f(f'{r}/delta_AURC/D3-D1')} | {f(f'{r}/delta_AURC/D3-D2')} | {f(f'{r}/delta_AURC/D1b-D1')} |" for r in REGIONS]
    if result["unstable_auroc_0.80"]:
        lines += ["", f"AUROC at 0.80 flagged unstable (< 10 failures): {', '.join(result['unstable_auroc_0.80'])}"]
    (OUT / "b28_results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(10, 3))
        for ax, r in zip(axes, REGIONS):
            sel = data[r]["sel"]; risk = data[r]["risk"][sel]
            for k in DETECTORS:
                order = np.argsort(-data[r][k][sel], kind="stable")
                ax.plot(np.arange(1, len(risk) + 1) / len(risk), np.cumsum(risk[order]) / np.arange(1, len(risk) + 1), label=k, lw=1)
            ax.set_title(r); ax.set_xlabel("coverage")
        axes[0].set_ylabel("selective risk (1 − Dice)"); axes[0].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(OUT / "risk_coverage.png", dpi=200); fig.savefig(OUT / "risk_coverage.pdf")
    except Exception as error:  # the figure is optional; the numbers above are the result
        print(f"figure skipped: {error}", flush=True)
    print(f"B28_DONE in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
