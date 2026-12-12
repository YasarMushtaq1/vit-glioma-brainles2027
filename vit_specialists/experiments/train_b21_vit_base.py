"""B21 stage 2: ViT-S/8 base segmentation model (ET, TC, WT), encoder from the B21 stage-1 MAE.

  python experiments/train_b21_vit_base.py train      [--no-mae] [--job-hours 23]
  python experiments/train_b21_vit_base.py finalize   [--no-mae]

AdamW, decoder/stem/head lr 3e-4, encoder layer-wise lr decay 0.75, weight decay 0.05, 10-epoch
warmup + cosine, grad clip 1.0, bf16, batch 2. Up to 150 epochs, validation every 2 epochs,
best by mean Dice, early stop after 30 epochs without gain. --no-mae is the ablation (random
encoder). finalize writes per-case metrics, the per-case Dice correlation with B9*, and report.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src  # noqa: E402,F401
from src.proposed.vit_seg_training import REGIONS, Run, RunConfig, case_dice, validation_loader  # noqa: E402

MAE_ENCODER = ROOT / "checkpoints/proposed_method/b21_mae/run_001/encoder_final.pth"
B9STAR = {"ET": 0.895500123500824, "TC": 0.9215636253356934, "WT": 0.9217754602432251, "Mean": 0.9129464030265808}
B9_PER_CASE = ROOT / "results/proposed_method/b9star_reference/per_case_metrics.csv"


def config(no_mae: bool, seed: int = 3) -> RunConfig:
    """Seed 3 is the B21 run. Seeds 4 and 5 are the B23 replicates (no-MAE only), same recipe, own run folders."""
    if seed != 3 and not no_mae:
        raise ValueError("B23 seed replicates are defined for the no-MAE base only")
    run = ("b21_vit_base_nomae/run_001" if no_mae else "b21_vit_base/run_001") if seed == 3 else f"b23_vit_base_nomae_seed{seed}/run_001"
    return RunConfig(
        experiment="B21 stage 2 — ViT-S/8 base model" + (" (ablation: no MAE init)" if no_mae else "")
                   + (f" — B23 seed replicate, seed {seed}" if seed != 3 else ""),
        run=run, out_channels=3, seed=seed,
        init="none" if no_mae else "mae", init_path="" if no_mae else str(MAE_ENCODER),
        lr_head=3e-4, llrd=0.75, weight_decay=0.05, warmup_epochs=10, epochs=150, val_every=2, patience=30)


def b9star_reference() -> dict[str, dict]:
    """Per-case B9* Dice for ET/TC/WT on the validation set (computed once, cached, hash-checked)."""
    if B9_PER_CASE.exists():
        return {r["case_ID"]: r for r in csv.DictReader(B9_PER_CASE.open())}
    from monai.metrics import DiceMetric
    from src.proposed.cnn_members import cnn_probabilities, integrity, load_b9star
    before = integrity(); model = load_b9star(); rows = []
    metric = DiceMetric(include_background=True, reduction="mean_batch")
    with torch.no_grad():
        for case, image, label in validation_loader():
            prediction = cnn_probabilities(model, image[None].cuda()) >= 0.5; truth = label.bool().cuda()
            metric(y_pred=prediction[None], y=truth[None])
            row = {"case_ID": case}
            for i, region in enumerate(REGIONS):
                row[f"{region}_Dice"] = case_dice(prediction[i], truth[i]); row[f"{region}_volume"] = int(truth[i].sum())
            rows.append(row)
    if integrity() != before:
        raise RuntimeError("B9* checkpoint changed")
    aggregate = dict(zip(REGIONS, metric.aggregate().cpu().tolist()))
    B9_PER_CASE.parent.mkdir(parents=True, exist_ok=True)
    with B9_PER_CASE.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    check = {r: {"recomputed": aggregate[r], "recorded": B9STAR[r], "abs_error": abs(aggregate[r] - B9STAR[r])}
             for r in REGIONS}
    (B9_PER_CASE.parent / "reproduction.json").write_text(json.dumps({
        "source": "B9* via cached validation volumes (lossless; = baseline evaluation input)",
        "regions": check, "checkpoint_sha256_unchanged": True, "test_scans_accessed": 0}, indent=2) + "\n")
    return {r["case_ID"]: {k: str(v) for k, v in r.items()} for r in rows}


def correlation(vit_rows: list[dict], b9: dict[str, dict]) -> dict:
    out = {}
    for region in REGIONS:  # scans with a non-empty reference only, as the primary Dice aggregates
        pairs = [(float(r[f"{region}_Dice"]), float(b9[r["case_ID"]][f"{region}_Dice"])) for r in vit_rows
                 if int(r[f"{region}_volume"]) > 0]
        pairs = [(a, b) for a, b in pairs if np.isfinite(a) and np.isfinite(b)]
        a, b = np.array(pairs).T
        out[region] = {"pearson_r": float(np.corrcoef(a, b)[0, 1]), "cases": len(pairs),
                       "vit_wins": int((a > b + 1e-12).sum()), "b9star_wins": int((b > a + 1e-12).sum())}
    return out


def finalize(no_mae: bool, seed: int = 3):
    run = Run(config(no_mae, seed)); metrics, rows, state = run.evaluate_best()
    b9 = b9star_reference(); corr = correlation(rows, b9)
    reproduction = json.loads((B9_PER_CASE.parent / "reproduction.json").read_text())
    gap = (B9STAR["Mean"] - metrics["Mean"]) * 100
    summary = {"status": "completed", **metrics, "best_epoch": state["best_epoch"], "epochs_run": state["epoch"],
               "gpu_hours": state["seconds"] / 3600, "correlation_with_B9star": corr, "B9star": B9STAR,
               "mean_gap_to_B9star_points": gap, "stop2_rule_triggered": gap > 3.0,
               "B9star_reproduction": reproduction["regions"], "test_scans_accessed": 0}
    (run.result / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    name = run.cfg.experiment
    lines = [f"# {name}", "",
             f"Best epoch {state['best_epoch']} of {state['epoch']} run; {state['seconds'] / 3600:.2f} GPU-hours (1 × H100). "
             "Validation set, 204 scans; standard Dice averaged over scans with a non-empty reference. Test scans accessed: 0.", "",
             "| Model | ET | TC | WT | Mean |", "|---|---:|---:|---:|---:|",
             f"| B9* | {B9STAR['ET']:.4f} | {B9STAR['TC']:.4f} | {B9STAR['WT']:.4f} | {B9STAR['Mean']:.4f} |",
             f"| ViT base{' (no MAE)' if no_mae else ''} | {metrics['ET']:.4f} | {metrics['TC']:.4f} | {metrics['WT']:.4f} | {metrics['Mean']:.4f} |", "",
             f"Mean Dice gap to B9*: {gap:+.2f} points (STOP 2 threshold: 3 points).", "",
             "## Per-case agreement with B9*", "",
             "Pearson correlation of per-case Dice over scans with a non-empty reference; lower means more independent errors, which is what fusion needs.", "",
             "| Region | Pearson r | Cases | ViT better | B9* better |", "|---|---:|---:|---:|---:|"]
    lines += [f"| {r} | {c['pearson_r']:.3f} | {c['cases']} | {c['vit_wins']} | {c['b9star_wins']} |" for r, c in corr.items()]
    lines += ["", "B9* per-case reference recomputed from the cached validation volumes; aggregate vs recorded B9* scores: "
              + ", ".join(f"{r} {v['recomputed']:.6f} (recorded {v['recorded']:.6f})" for r, v in reproduction["regions"].items()) + "."]
    (run.result / "report.md").write_text("\n".join(lines) + "\n")
    run.emit(f"finalize: ET={metrics['ET']:.4f} TC={metrics['TC']:.4f} WT={metrics['WT']:.4f} Mean={metrics['Mean']:.4f} "
             f"gap={gap:+.2f} r(ET,TC,WT)=" + ",".join(f"{c['pearson_r']:.3f}" for c in corr.values()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("train", "finalize"))
    p.add_argument("--no-mae", action="store_true")
    p.add_argument("--job-hours", type=float, default=23.0)
    p.add_argument("--seed", type=int, default=3, help="3 = B21 run; 4, 5 = B23 replicates (no-MAE only)")
    p.add_argument("--smoke", action="store_true", help="1 epoch + 1 validation into results/.../smoke_b21_base (delete after)")
    a = p.parse_args()
    if a.smoke:
        from dataclasses import replace
        cfg = replace(config(True), run="smoke_b21_base/run_001", epochs=1, val_every=1, warmup_epochs=1)
        Run(cfg).train(1.0); return
    if a.stage == "train":
        if not a.no_mae and not MAE_ENCODER.exists():
            raise FileNotFoundError(f"B21 encoder not found: {MAE_ENCODER}")
        finished = Run(config(a.no_mae, a.seed)).train(a.job_hours)
        sys.exit(0 if finished else 3)  # 3 = resubmit to resume
    finalize(a.no_mae, a.seed)


if __name__ == "__main__":
    main()
