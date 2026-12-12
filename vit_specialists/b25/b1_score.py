"""B25/B1 §7 scoring and tests on validation (b16 env, CPU). Validation only.

  python b25/b1_score.py score [--workers 24]   # standard Dice / HD95 per row (B24 scorer, unchanged)
  python b25/b1_score.py stats                  # after the lesion-wise metric: table, claims 1-3, Wilcoxon

score: every row folder in results/b25_b1/val/rows/ -> per_scan.csv and summary.json (b24_fusion_val._score +
b24_metrics.aggregate, the same as every B24 row). Check: R0 reproduces the B24 nnunet_primary summary (1e-9).
stats (pre-declaration §6-§7, addendum 03): lesion-wise = mean over 204 scans of the official per-scan values in each
row's lesionwise.csv. Claims 1 (R4 > R1) and 2 (R4 > R5): paired two-sided Wilcoxon signed-rank on per-scan lesion-wise
Dice per region (6 tests; provisional and unadjusted until R8/R9 complete the Holm family of 9). Claim 3: every region's
standard Dice of R4 within -0.002 of R0. Writes results/b25_b1/val/b1_val_table.{json,md}.
When R8 (ResEnc L) and R9 (ResEnc L + B1) are present: claim 4 (R9 vs R8, same test, 3 more tests) and Holm correction
over the full pre-declared family of 9 (claims 1, 2, 4 x ET/TC/WT; pre-declaration §7); raw and adjusted p are reported.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
VAL = ROOT / "results/b25_b1/val"
REGIONS = ("ET", "TC", "WT")
ORDER = ["R0_nnunet_primary", "R1_size_thresholds", "R2_fold_uncertainty", "R3_fold_ensemble", "R4_cross_arch",
         "R5_within_arch", "R6_vit_only", "R7_fixed_threshold", "R4_cross_arch_scanmod5", "R5_within_arch_scanmod5",
         "R6_vit_only_scanmod5", "R7_fixed_threshold_scanmod5"]
RESENCL_ROWS = ["R8_resencl", "R9_resencl_b1"]


def holm(p: list[float]) -> list[float]:
    order = sorted(range(len(p)), key=lambda i: p[i]); m = len(p); adj = [0.0] * m; running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i])); adj[i] = running
    return adj


def score(workers: int):
    from baselines.b24_fusion_val import _score
    from baselines.b24_metrics import aggregate
    ids = sorted((ROOT / "baselines/splits/val_ids.txt").read_text().split())
    for folder in sorted((VAL / "rows").iterdir()):
        if (folder / "summary.json").exists():
            continue
        with get_context("spawn").Pool(workers) as pool:
            rows = pool.map(_score, [(c, str(folder / "masks" / f"{c}.npz")) for c in ids], chunksize=2)
        with open(folder / "per_scan.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        summary = aggregate(rows); summary.update({"row": folder.name, "scans": len(rows)})
        (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(folder.name, json.dumps({k: round(v, 4) for k, v in summary.items() if isinstance(v, float)}), flush=True)
    r0 = json.loads((VAL / "rows/R0_nnunet_primary/summary.json").read_text())
    b24 = json.loads((ROOT / "results/baselines/b24_val/nnunet_primary/summary.json").read_text())
    worst = max(abs(r0[k] - b24[k]) for k in ("ET_Dice", "TC_Dice", "WT_Dice", "ET_HD95", "TC_HD95", "WT_HD95"))
    if worst > 1e-9:
        raise SystemExit(f"R0 does not reproduce B24 nnunet_primary (max diff {worst:.3e})")
    print(f"R0 reproduces B24 nnunet_primary (max diff {worst:.1e})", flush=True)


def lesionwise(folder: Path) -> dict:
    rows = list(csv.DictReader((folder / "lesionwise.csv").open()))
    if len(rows) != 204:
        raise SystemExit(f"{folder}: {len(rows)} lesion-wise rows")
    return {r["case_ID"]: r for r in rows}


def stats():
    from scipy.stats import wilcoxon
    table, per_scan = {}, {}
    full = all((VAL / "rows" / name / "lesionwise.csv").exists() for name in RESENCL_ROWS)
    for name in ORDER + (RESENCL_ROWS if full else []):
        folder = VAL / "rows" / name
        summary, lw = json.loads((folder / "summary.json").read_text()), lesionwise(folder)
        per_scan[name] = lw
        entry = {f"{r}_Dice": summary[f"{r}_Dice"] for r in REGIONS}
        entry["Mean_Dice"] = summary["Mean_Dice"]
        for r in REGIONS:
            entry[f"{r}_LW_Dice"] = statistics.fmean(float(v[f"{r}_LW_Dice"]) for v in lw.values())
            entry[f"{r}_LW_HD95"] = statistics.fmean(float(v[f"{r}_LW_HD95"]) for v in lw.values())
        entry["Mean_LW_Dice"] = statistics.fmean(entry[f"{r}_LW_Dice"] for r in REGIONS)
        table[name] = entry
    ids = sorted(per_scan["R0_nnunet_primary"])
    tests = []
    claims = [("1: R4 > R1", "R4_cross_arch", "R1_size_thresholds"), ("2: R4 > R5", "R4_cross_arch", "R5_within_arch")]
    if full:
        claims.append(("4: R9 vs R8", "R9_resencl_b1", "R8_resencl"))
    for claim, a, b in claims:
        for r in REGIONS:
            x = [float(per_scan[a][c][f"{r}_LW_Dice"]) for c in ids]; y = [float(per_scan[b][c][f"{r}_LW_Dice"]) for c in ids]
            diff = [u - v for u, v in zip(x, y)]
            nonzero = sum(d != 0 for d in diff)
            p = float(wilcoxon(x, y).pvalue) if nonzero else 1.0
            tests.append({"claim": claim, "region": r, "mean_difference": statistics.fmean(diff), "scans_differing": nonzero,
                          "p_unadjusted": p})
    if full:
        for t, adjusted in zip(tests, holm([t["p_unadjusted"] for t in tests])):
            t["p_holm9"] = adjusted
    claim3 = {r: table["R4_cross_arch"][f"{r}_Dice"] - table["R0_nnunet_primary"][f"{r}_Dice"] for r in REGIONS}
    status = ("validation, out-of-fold (patient-grouped CV, addendum 03); full family of 9 tests, Holm-adjusted" if full else
              "validation, out-of-fold (patient-grouped CV, addendum 03); R8/R9 pending; Holm over 9 tests pending")
    out = {"status": status,
           "rows": table, "tests_provisional_unadjusted": tests,
           "claim3_R4_minus_R0_standard_Dice": claim3, "claim3_holds": all(v >= -0.002 for v in claim3.values())}
    (VAL / "b1_val_table.json").write_text(json.dumps(out, indent=2) + "\n")
    keys = ["ET_Dice", "TC_Dice", "WT_Dice", "Mean_Dice", "ET_LW_Dice", "TC_LW_Dice", "WT_LW_Dice", "Mean_LW_Dice",
            "ET_LW_HD95", "TC_LW_HD95", "WT_LW_HD95"]
    lines = ["| Row | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for name, e in table.items():
        lines.append(f"| {name} | " + " | ".join(f"{e[k]:.4f}" if "Dice" in k else f"{e[k]:.2f}" for k in keys) + " |")
    holm_col = full
    lines += ["", "| Claim | Region | Mean diff (LW Dice) | Scans differing | p (unadjusted) |" + (" p (Holm, 9) |" if holm_col else ""),
              "|---|---|---|---|---|" + ("---|" if holm_col else "")]
    lines += [f"| {t['claim']} | {t['region']} | {t['mean_difference']:+.4f} | {t['scans_differing']} | {t['p_unadjusted']:.3g} |"
              + (f" {t['p_holm9']:.3g} |" if holm_col else "") for t in tests]
    lines += ["", "Claim 3 (R4 - R0 standard Dice, must be >= -0.002): "
              + ", ".join(f"{r} {v:+.4f}" for r, v in claim3.items()) + f" -> {'holds' if out['claim3_holds'] else 'FAILS'}"]
    (VAL / "b1_val_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("stage", choices=("score", "stats"))
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    score(args.workers) if args.stage == "score" else stats()


if __name__ == "__main__":
    main()
