"""B24 POST-HOC DIAGNOSTIC 01: comparison table (stdlib only). Validation only.

  python3 baselines/b24_posthoc_segmamba_compare.py

Rows: segmamba_primary (scored, pre-declared), posthoc_segmamba_region_rule (post-hoc diagnostic), and
fusion_segmamba_vit_seed{3,4,5} (pre-declared) with their mean +- sample std over seeds. Standard Dice / HD95 from each
row's summary.json; lesion-wise = mean over the 204 scans of the official per-scan values in lesionwise.csv (the same
computation as b24_fusion_summary.py). Writes results/baselines/b24_val/posthoc_segmamba_compare.{json,md}.
"""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baselines.b24_fusion_summary import OUT, REGIONS, SEEDS, lesionwise  # noqa: E402

KEYS = [f"{r}_Dice" for r in REGIONS] + ["Mean_Dice"] + [f"{r}_LW_Dice" for r in REGIONS] + ["Mean_LW_Dice"] + \
       [f"{r}_LW_HD95" for r in REGIONS]


def row(name: str) -> dict:
    summary = json.loads((OUT / name / "summary.json").read_text())
    out = {k: summary[k] for k in KEYS if k in summary}
    out.update(lesionwise(OUT / name / "lesionwise.csv"))
    out["Mean_LW_Dice"] = statistics.fmean(out[f"{r}_LW_Dice"] for r in REGIONS)
    return out


def main():
    rows = {"SegMamba scored (argmax label map; pre-declared)": row("segmamba_primary"),
            "SegMamba region rule >= 0.5, no ViT (POST-HOC DIAGNOSTIC)": row("posthoc_segmamba_region_rule")}
    seeds = {s: row(f"fusion_segmamba_vit_seed{s}") for s in SEEDS}
    for s in SEEDS:
        rows[f"SegMamba + ViT fusion, seed {s} (pre-declared)"] = seeds[s]
    rows["SegMamba + ViT fusion, mean over seeds"] = {k: statistics.fmean(seeds[s][k] for s in SEEDS) for k in KEYS}
    std = {k: statistics.stdev(seeds[s][k] for s in SEEDS) for k in KEYS}
    (OUT / "posthoc_segmamba_compare.json").write_text(json.dumps({"status": "POST-HOC DIAGNOSTIC; no pre-declared result "
                                                                  "or selection changed", "rows": rows,
                                                                  "fusion_seed_std": std}, indent=2) + "\n")
    lines = ["| Row | " + " | ".join(KEYS) + " |", "|---" * (len(KEYS) + 1) + "|"]
    for name, values in rows.items():
        lines.append(f"| {name} | " + " | ".join(f"{values[k]:.4f}" if "Dice" in k else f"{values[k]:.2f}" for k in KEYS) + " |")
    lines.append("| fusion seed std | " + " | ".join(f"{std[k]:.4f}" if "Dice" in k else f"{std[k]:.2f}" for k in KEYS) + " |")
    (OUT / "posthoc_segmamba_compare.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
