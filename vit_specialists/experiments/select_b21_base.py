"""STOP 2: compare the B21 stage-2 bases (with vs without MAE) and apply the pre-declared base-selection rule.

  python experiments/select_b21_base.py        (CPU only; reads finished summaries, writes no checkpoints)

Writes results/proposed_method/b21_base_selection/{summary.json,report.md} and refreshes the selection
status of every finished specialist (and therefore which B22 run is the one of record).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.train_b21_vit_specialist import B9STAR, base_run, base_selection, relabel  # noqa: E402

OUT = ROOT / "results/proposed_method/b21_base_selection"
REGIONS = ("ET", "TC", "WT")
NAMES = {"mae": "ViT base, MAE init", "nomae": "ViT base, no MAE (ablation)"}


def load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def main():
    selection = base_selection()
    if selection["status"] != "decided":
        raise SystemExit(f"base selection still pending: {selection['base_mean_dice']}")
    bases = {b: load(base_run(b) / "summary.json") for b in ("mae", "nomae")}
    mae = load(ROOT / "results/proposed_method/b21_mae/run_001/summary.json")
    specialists = {}
    for base in ("mae", "nomae"):
        for region in REGIONS:
            path = ROOT / f"results/proposed_method/b21_vit_spec_{region.lower()}_{base}/run_001/summary.json"
            if path.exists():
                relabel(region, base); specialists[(base, region)] = load(path)
    fusion = {b: load(ROOT / f"results/proposed_method/b22_vit_cnn_fusion/run_001_{b}/summary.json") for b in ("mae", "nomae")}
    chosen = selection["selected"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps({
        "selection": selection, "bases": bases, "mae_pretraining": mae,
        "specialists": {f"{b}/{r}": s for (b, r), s in specialists.items()},
        "b22_of_record": f"b22_vit_cnn_fusion/run_001_{chosen}" if fusion[chosen] else None,
        "test_scans_accessed": 0}, indent=2) + "\n")

    lines = ["# STOP 2 — B21 base with vs without MAE, and the base-selection rule", "",
             f"Rule (declared before either base finished): {selection['rule']}", "",
             "| Model | ET | TC | WT | Mean | Best epoch | GPU-h | r(ET) | r(TC) | r(WT) |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
             f"| B9* | {B9STAR['ET']:.4f} | {B9STAR['TC']:.4f} | {B9STAR['WT']:.4f} | {sum(B9STAR.values()) / 3:.4f} | | | | | |"]
    for base, s in bases.items():
        c = s["correlation_with_B9star"]
        lines.append(f"| {NAMES[base]}{' ✓' if base == chosen else ''} | {s['ET']:.4f} | {s['TC']:.4f} | {s['WT']:.4f} | {s['Mean']:.4f} | "
                     f"{s['best_epoch']} | {s['gpu_hours']:.2f} | " + " | ".join(f"{c[r]['pearson_r']:.3f}" for r in REGIONS) + " |")
    gain = (bases["mae"]["Mean"] - bases["nomae"]["Mean"]) * 100
    lines += ["", f"r = Pearson correlation of per-scan Dice with B9* (non-empty references). MAE pretraining: "
              + (f"{mae['epochs_completed']} epochs, {mae['gpu_hours']:.2f} GPU-h." if mae else "summary not found.")
              + f" MAE init changes mean Dice by {gain:+.2f} points.", "",
              f"**Selected base: {NAMES[chosen]}.** Specialists and B22 from the other base are kept for comparison only.", "",
              "## Specialists", "", "| Base | Region | Dice | Base, same channel | B9* | Status |", "|---|---|---:|---:|---:|---|"]
    for (base, region), s in specialists.items():
        status = load(ROOT / f"results/proposed_method/b21_vit_spec_{region.lower()}_{base}/run_001/summary.json")["selection_status"]
        lines.append(f"| {base} | {region} | {s[region]:.4f} | {s['base_same_channel']:.4f} | {s['B9star']:.4f} | {status} |")
    missing = [r for r in REGIONS if (chosen, r) not in specialists]
    lines += ["", ("Specialists still to train from the selected base: " + ", ".join(missing) + "." if missing else
                   "All three specialists exist for the selected base."), "", "## B22", ""]
    for base, f in fusion.items():
        if f:
            t = f["table"]["B22 (primary)"]
            lines.append(f"- {base} base: ET {t['ET']:.4f}, TC {t['TC']:.4f}, WT {t['WT']:.4f}, mean {t['Mean']:.4f}; "
                         f"rule met: {f['rule_met']}; {'of record' if base == chosen else 'not of record'}.")
    if not fusion[chosen]:
        lines.append(f"- No B22 run yet from the selected ({chosen}) base.")
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
