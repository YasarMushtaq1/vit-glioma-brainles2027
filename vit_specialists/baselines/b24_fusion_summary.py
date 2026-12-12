"""B24 Stage 2: combine the three seed rows of a baseline + ViT base fusion (stdlib only). Validation only.

  python3 baselines/b24_fusion_summary.py --baseline nnunet

Reads results/baselines/b24_val/fusion_<baseline>_vit_seed{3,4,5}/summary.json and lesionwise.csv. Lesion-wise
values per row = mean over the 204 scans of the official per-scan lesion-wise Dice / HD95. Reports per-seed values and
mean +- sample std (ddof 1) over the seeds. Cost = baseline primary (params, s/scan from its timing.json) + ViT base
(params and s/scan as recorded in B23). Writes results/baselines/b24_val/fusion_<baseline>_vit.json.
"""
import argparse
import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/baselines/b24_val"
SEEDS = (3, 4, 5)
REGIONS = ("ET", "TC", "WT")
B23 = ROOT / "results/proposed_method/b23_seed_replicates/validation/summary.json"


def lesionwise(path: Path) -> dict:
    rows = list(csv.DictReader(path.open()))
    if len(rows) != 204:
        raise SystemExit(f"{path}: {len(rows)} rows")
    out = {}
    for region in REGIONS:
        out[f"{region}_LW_Dice"] = statistics.fmean(float(r[f"{region}_LW_Dice"]) for r in rows)
        out[f"{region}_LW_HD95"] = statistics.fmean(float(r[f"{region}_LW_HD95"]) for r in rows)
    return out


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--baseline", required=True)
    args = parser.parse_args()
    per_seed = {}
    for seed in SEEDS:
        folder = OUT / f"fusion_{args.baseline}_vit_seed{seed}"
        summary = json.loads((folder / "summary.json").read_text())
        if summary["scans"] != 204:
            raise SystemExit(f"{folder}: {summary['scans']} scans")
        per_seed[seed] = {k: v for k, v in summary.items() if isinstance(v, float)} | lesionwise(folder / "lesionwise.csv")
    keys = list(per_seed[SEEDS[0]])
    combined = {k: {"mean": statistics.fmean(per_seed[s][k] for s in SEEDS), "std": statistics.stdev(per_seed[s][k] for s in SEEDS),
                    "per_seed": [per_seed[s][k] for s in SEEDS]} for k in keys}
    timing = json.loads((OUT / f"{args.baseline}_primary/timing.json").read_text())
    b23 = json.loads(B23.read_text())
    cost = {"params": timing["params"] + b23["params"]["base"],
            "s_per_scan": timing["s_per_scan_excl_first2"] + b23["member_seconds_per_scan"]["base"],
            "parts": {f"{args.baseline}_primary": {"params": timing["params"], "s_per_scan": timing["s_per_scan_excl_first2"]},
                      "vit_base": {"params": b23["params"]["base"], "s_per_scan": b23["member_seconds_per_scan"]["base"]}}}
    record = {"baseline": args.baseline, "seeds": SEEDS, "mean_std": combined, "cost": cost, "validation_scans": 204,
              "test_scans_accessed": 0}
    (OUT / f"fusion_{args.baseline}_vit.json").write_text(json.dumps(record, indent=2) + "\n")
    for k in keys:
        c = combined[k]
        print(f"{k:14s} {c['mean']:.4f} +- {c['std']:.4f}   " + "  ".join(f"s{s} {v:.4f}" for s, v in zip(SEEDS, c["per_seed"])))
    print(f"cost: {cost['params'] / 1e6:.2f} M params, {cost['s_per_scan']:.3f} s/scan")


if __name__ == "__main__":
    main()
