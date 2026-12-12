"""B21 stage 3: one-region ViT specialist, initialised from a B21 stage-2 base model.

  python experiments/train_b21_vit_specialist.py train    --region ET --base nomae
  python experiments/train_b21_vit_specialist.py finalize --region ET --base nomae
  python experiments/train_b21_vit_specialist.py relabel  --region ET --base nomae   (CPU; refresh selection status)

Base checkpoint: the stage-2 run's best.pth, chosen by the pre-declared rule (best validation
mean Dice). All weights except the head are copied (hash-verified); the 1-channel head is new.
B14 recipe: binary Dice on the region only (baseline DiceLoss), encoder lr 3e-5, decoder/stem/head
lr 1e-4, cosine without warmup, weight decay 0.05, grad clip 1.0, bf16, batch 2, 30 epochs,
validation every epoch, best by that region's Dice.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src  # noqa: E402,F401
from src.proposed.vit_seg_training import Run, RunConfig  # noqa: E402

B9STAR = {"ET": 0.895500123500824, "TC": 0.9215636253356934, "WT": 0.9217754602432251}
SELECTION_RULE = ("Specialists (and therefore B22) use the stage-2 base with the higher validation mean Dice "
                  "(ET, TC, WT); a tie goes to the MAE base. Decided only once both bases have finished.")


def base_run(base: str, seed: int = 3) -> Path:
    if seed != 3:
        return ROOT / f"results/proposed_method/b23_vit_base_nomae_seed{seed}/run_001"
    return ROOT / "results/proposed_method" / ("b21_vit_base_nomae" if base == "nomae" else "b21_vit_base") / "run_001"


def base_selection() -> dict:
    """The pre-declared base-selection rule; 'pending' until both stage-2 summaries exist."""
    means = {}
    for base in ("mae", "nomae"):
        path = base_run(base) / "summary.json"
        if path.exists():
            means[base] = json.loads(path.read_text())["Mean"]
    if len(means) < 2:
        return {"status": "pending", "selected": None, "base_mean_dice": means, "rule": SELECTION_RULE}
    return {"status": "decided", "selected": "mae" if means["mae"] >= means["nomae"] else "nomae",
            "base_mean_dice": means, "rule": SELECTION_RULE}


def selection_label(base: str) -> str:
    s = base_selection()
    return "provisional" if s["status"] == "pending" else ("selected" if s["selected"] == base else "not selected")


def config(region: str, base: str, seed: int = 3) -> RunConfig:
    """Seed 3 is the B21 run. Seeds 4 and 5 (B23 replicates) start from the same-seed no-MAE base."""
    if seed != 3 and base != "nomae":
        raise ValueError("B23 seed replicates are defined for the no-MAE base only")
    checkpoint = ROOT / "checkpoints/proposed_method" / base_run(base, seed).parent.name / "run_001/best.pth"
    run = f"b21_vit_spec_{region.lower()}_{base}/run_001" if seed == 3 else f"b23_vit_spec_{region.lower()}_nomae_seed{seed}/run_001"
    return RunConfig(
        experiment=f"B21 stage 3 — ViT {region} specialist (from {'no-MAE' if base == 'nomae' else 'MAE'} base)"
                   + (f" — B23 seed replicate, seed {seed}" if seed != 3 else ""),
        run=run, out_channels=1, region=region, init="base", seed=seed,
        init_path=str(checkpoint), lr_head=1e-4, lr_encoder=3e-5, llrd=None, weight_decay=0.05,
        warmup_epochs=0, epochs=30, val_every=1, patience=30)


def finalize(region: str, base: str, seed: int = 3):
    run = Run(config(region, base, seed)); metrics, _, state = run.evaluate_best()
    base_summary = json.loads((base_run(base, seed) / "summary.json").read_text())
    value, base_value, b9 = metrics[region], base_summary[region], B9STAR[region]
    summary = {"status": "completed", "base": base, "seed": seed, "region": region, region: value, "best_epoch": state["best_epoch"],
               "epochs_run": state["epoch"], "gpu_hours": state["seconds"] / 3600, "base_same_channel": base_value,
               "delta_vs_base": value - base_value, "B9star": b9, "delta_vs_B9star": value - b9, "test_scans_accessed": 0}
    label = write_outputs(run.result, run.cfg.experiment, summary)
    run.emit(f"finalize [{label}]: {region}={value:.4f} base={base_value:.4f} B9*={b9:.4f}")


def write_outputs(result: Path, experiment: str, summary: dict) -> str:
    """(Re)writes summary.json and report.md with the current state of the base-selection rule."""
    base, region = summary["base"], summary["region"]
    selection, label = base_selection(), selection_label(base)
    summary.update(selection_status=label, base_selection=selection)
    note = {"provisional": "**Provisional:** the base-selection rule is still pending (the MAE base has not finished).",
            "selected": f"**Selected:** the {base} base won the base-selection rule.",
            "not selected": f"**Not selected:** the base-selection rule chose the {selection['selected']} base; "
                            "this specialist is not a B22 member."}[label]
    value, base_value, b9 = summary[region], summary["base_same_channel"], summary["B9star"]
    (result / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (result / "report.md").write_text(f"""# {experiment}

{note} Rule: {SELECTION_RULE}

Best epoch {summary['best_epoch']} of {summary['epochs_run']}; {summary['gpu_hours']:.2f} GPU-hours (1 × H100). Validation, 204 scans; test scans accessed: 0.

| Model | {region} Dice |
|---|---:|
| B9* | {b9:.4f} |
| ViT base, same channel | {base_value:.4f} |
| **ViT {region} specialist** | **{value:.4f}** |

Change vs base: {(value - base_value) * 100:+.2f} points; vs B9*: {(value - b9) * 100:+.2f} points.
""")
    return label


def relabel(region: str, base: str, seed: int = 3):
    """CPU only: refresh the selection status of a finished specialist without re-evaluating it."""
    cfg = config(region, base, seed); result = ROOT / "results/proposed_method" / cfg.run
    summary = json.loads((result / "summary.json").read_text()); summary.setdefault("base", base)
    print(f"{cfg.run}: {write_outputs(result, cfg.experiment, summary)}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("train", "finalize", "relabel"))
    p.add_argument("--region", choices=("ET", "TC", "WT"), required=True)
    p.add_argument("--base", choices=("nomae", "mae"), required=True)
    p.add_argument("--job-hours", type=float, default=23.0)
    p.add_argument("--seed", type=int, default=3, help="3 = B21 run; 4, 5 = B23 replicates (no-MAE base only)")
    a = p.parse_args()
    if a.stage == "train":
        cfg = config(a.region, a.base, a.seed)
        if not Path(cfg.init_path).exists():
            raise FileNotFoundError(cfg.init_path)
        sys.exit(0 if Run(cfg).train(a.job_hours) else 3)
    (finalize if a.stage == "finalize" else relabel)(a.region, a.base, a.seed)


if __name__ == "__main__":
    main()
