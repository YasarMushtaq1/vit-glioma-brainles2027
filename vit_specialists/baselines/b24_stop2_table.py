"""B24 STOP 2: the complete validation table (204 scans) before the one-shot test. Reads recorded results only; nothing
is recomputed, selected or changed. Plain Python (no third-party packages).

  python baselines/b24_stop2_table.py

Rows: baseline primary and whole-scan-selected rows (nnU-Net, SegMamba), the other recorded baseline rows (final
checkpoint, no mirroring), baseline + ViT base fusions (mean +- sample std over ViT seeds 3/4/5), our frozen models
rescored (B16; tiers a/b/c, mean +- std over seeds), and the post-hoc SegMamba region-rule diagnostic (labelled).
Metrics: standard Dice and HD95 (summary.json, B24 evaluator), official lesion-wise Dice and HD95 (mean over the 204
scans of each row's lesionwise.csv). Checks: every row has 204 per-scan and 204 lesion-wise rows; our models passed the
B23 reproduction check (ours_rescore_checks.json). Writes results/baselines/b24_val/stop2_validation_table.{md,json}.
"""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / "results/baselines/b24_val"
REGIONS = ("ET", "TC", "WT")
SEEDS = (3, 4, 5)
GROUPS = [
    ("Baselines (pre-declared rows)", [
        ("nnU-Net primary", ["nnunet_primary"]),
        ("nnU-Net whole-scan selected (= primary: checkpoint_best)", ["nnunet_primary"]),
        ("SegMamba primary", ["segmamba_primary"]),
        ("SegMamba whole-scan selected (epoch 1000)", ["segmamba_selected"])]),
    ("Baseline + ViT base fusion (½ + ½, ≥ 0.5; mean ± std over ViT seeds 3/4/5)", [
        ("nnU-Net + ViT", [f"fusion_nnunet_vit_seed{s}" for s in SEEDS]),
        ("SegMamba + ViT", [f"fusion_segmamba_vit_seed{s}" for s in SEEDS])]),
    ("Our frozen models, rescored (new metrics on frozen models)", [
        ("B16", ["ours_b16"]),
        ("Tier (a)", [f"ours_tier_a_seed{s}" for s in SEEDS]),
        ("Tier (b)", [f"ours_tier_b_seed{s}" for s in SEEDS]),
        ("Tier (c)", [f"ours_tier_c_seed{s}" for s in SEEDS])]),
    ("Other recorded baseline rows (reference)", [
        ("nnU-Net final checkpoint", ["nnunet_final"]),
        ("nnU-Net primary, no mirroring", ["nnunet_notta"]),
        ("SegMamba final checkpoint", ["segmamba_final"]),
        ("SegMamba primary, no mirroring", ["segmamba_notta"])]),
    ("Post-hoc diagnostic (not pre-declared; B24 post-hoc 01)", [
        ("SegMamba alone, fusion's region rule (≥ 0.5)", ["posthoc_segmamba_region_rule"])]),
]
KEYS = ([f"{r}_Dice" for r in REGIONS] + ["Mean_Dice"] + [f"{r}_HD95" for r in REGIONS]
        + [f"{r}_LW_Dice" for r in REGIONS] + ["Mean_LW_Dice"] + [f"{r}_LW_HD95" for r in REGIONS])


def row_metrics(folder: str) -> dict:
    d = VAL / folder
    summary = json.loads((d / "summary.json").read_text())
    per_scan = list(csv.DictReader((d / "per_scan.csv").open()))
    lw = list(csv.DictReader((d / "lesionwise.csv").open()))
    if len(per_scan) != 204 or len(lw) != 204 or len({r["case_ID"] for r in lw}) != 204:
        raise SystemExit(f"{folder}: {len(per_scan)} per-scan rows, {len(lw)} lesion-wise rows")
    out = {k: summary[k] for k in KEYS if k in summary}
    for r in REGIONS:
        out[f"{r}_LW_Dice"] = statistics.fmean(float(x[f"{r}_LW_Dice"]) for x in lw)
        out[f"{r}_LW_HD95"] = statistics.fmean(float(x[f"{r}_LW_HD95"]) for x in lw)
    out["Mean_LW_Dice"] = statistics.fmean(out[f"{r}_LW_Dice"] for r in REGIONS)
    return out


def main():
    checks = json.loads((VAL / "ours_rescore_checks.json").read_text())
    worst = max(checks["worst_per_scan"].values())
    if worst > checks["per_scan_tolerance"]:
        raise SystemExit("our models' rescoring did not pass the reproduction check")
    table, lines = {}, ["# B24 STOP 2 — complete validation table (204 scans, 182 patients)", "",
                        "Standard Dice and HD95: B24 evaluator (scans with a non-empty reference). Lesion-wise: official "
                        "BraTS 2023 GLI code, mean over all 204 scans. Seeded rows: mean ± sample std over ViT seeds 3/4/5.",
                        "", "| Row | ET | TC | WT | **Mean Dice** | HD95 ET | HD95 TC | HD95 WT | LW ET | LW TC | LW WT | "
                        "**Mean LW Dice** | LW HD95 ET | LW HD95 TC | LW HD95 WT |", "|---" * 15 + "|"]
    for title, rows in GROUPS:
        lines.append(f"| *{title}* |" + " |" * 14)
        for name, folders in rows:
            per = [row_metrics(f) for f in folders]
            entry = {"folders": folders}
            cells = []
            for k in KEYS:
                values = [p[k] for p in per]
                mean = statistics.fmean(values); sd = statistics.stdev(values) if len(values) > 1 else None
                entry[k] = {"mean": mean, "std": sd, "per_seed": values if len(values) > 1 else None}
                digits = 2 if "HD95" in k else 4
                cell = f"{mean:.{digits}f}" + (f" ± {sd:.{digits}f}" if sd is not None else "")
                cells.append(f"**{cell}**" if k in ("Mean_Dice", "Mean_LW_Dice") else cell)
            table[name] = entry
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", f"Checks: every row 204 per-scan and 204 lesion-wise rows; our models reproduce B23 (worst per-scan "
              f"difference {worst:.1e}, tolerance {checks['per_scan_tolerance']}). Test split not read."]
    (VAL / "stop2_validation_table.md").write_text("\n".join(lines) + "\n")
    (VAL / "stop2_validation_table.json").write_text(json.dumps({"rows": table, "test_scans_accessed": 0}, indent=1) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
