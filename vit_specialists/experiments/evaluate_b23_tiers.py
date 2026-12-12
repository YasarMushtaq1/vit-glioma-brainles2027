"""B23 validation: three fixed cost tiers for seeds 3, 4, 5 (pre-declared in results/proposed_method/b23_seed_replicates).

  python experiments/evaluate_b23_tiers.py

  (a) ViT base alone            (b) 1/2 B9* + 1/2 ViT base on every region
  (c) B22: ET 1/3 B9* + 1/3 B14 + 1/3 ViT-ET; TC, WT 1/2 B9* + 1/2 ViT specialist
Threshold 0.5 on averaged probabilities; DiceMetric(include_background=True, reduction="mean_batch").
Reports per-seed scores and mean ± sample std (ddof 1) over seeds, plus params, s/scan and training GPU-hours per tier.

Checks: every ViT member alone matches its recorded per-case Dice on every scan (2e-3; abort on the first miss);
seed 3 tiers (a) and (c) reproduce the recorded B21 base and B22 scores (1e-4); CNN SHA-256 before and after.
Validation only; test scans accessed: 0.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from monai.metrics import DiceMetric

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src  # noqa: E402,F401
from experiments.train_b21_vit_base import config as base_config  # noqa: E402
from experiments.train_b21_vit_specialist import config as spec_config  # noqa: E402
from src.proposed.b21_vit3d import ViTSeg3D  # noqa: E402
from src.proposed.cnn_members import cnn_probabilities, integrity, load_b14, load_b9star  # noqa: E402
from src.proposed.vit_seg_training import case_dice, validation_loader, vit_probabilities  # noqa: E402

SEEDS = (3, 4, 5)
REGIONS = ("ET", "TC", "WT")
TIERS = ("(a) ViT base alone", "(b) B9* + ViT base", "(c) B22")
THRESHOLD, PER_SCAN_TOLERANCE, AGGREGATE_TOLERANCE = 0.5, 2e-3, 1e-4
RESULTS, CKPTS = ROOT / "results/proposed_method", ROOT / "checkpoints/proposed_method"
OUT = RESULTS / "b23_seed_replicates/validation"
B22_SUMMARY = RESULTS / "b22_vit_cnn_fusion/run_001_nomae/summary.json"


def runs(seed: int) -> dict[str, str]:
    return {"base": base_config(True, seed).run, **{r: spec_config(r, "nomae", seed).run for r in REGIONS}}


def load_vit(run: str, channels: int) -> torch.nn.Module:
    model = ViTSeg3D(out_channels=channels)
    model.load_state_dict(torch.load(CKPTS / run / "best.pth", map_location="cpu", weights_only=False)["model"], strict=True)
    model = model.cuda().eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def tier_masks(p9, p14, base, spec) -> dict[str, torch.Tensor]:
    return {TIERS[0]: base >= THRESHOLD,
            TIERS[1]: (.5 * p9 + .5 * base) >= THRESHOLD,
            TIERS[2]: torch.stack([((p9[0] + p14 + spec["ET"]) / 3) >= THRESHOLD, (.5 * p9[1] + .5 * spec["TC"]) >= THRESHOLD,
                                   (.5 * p9[2] + .5 * spec["WT"]) >= THRESHOLD])}


def mean_std(values: list[float]) -> dict:
    return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)), "per_seed": values}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    run_names = {seed: runs(seed) for seed in SEEDS}
    recorded = {}  # (seed, member, region) -> {case: Dice}
    for seed, names in run_names.items():
        rows = list(csv.DictReader((RESULTS / names["base"] / "per_case_metrics.csv").open()))
        for region in REGIONS:
            recorded[(seed, "base", region)] = {r["case_ID"]: float(r[f"{region}_Dice"]) for r in rows}
            spec_rows = csv.DictReader((RESULTS / names[region] / "per_case_metrics.csv").open())
            recorded[(seed, region, region)] = {r["case_ID"]: float(r[f"{region}_Dice"]) for r in spec_rows}

    before = integrity()
    b9, b14 = load_b9star(), load_b14()
    vits = {seed: {"base": load_vit(n["base"], 3), **{r: load_vit(n[r], 1) for r in REGIONS}} for seed, n in run_names.items()}
    params = {"B9*": sum(p.numel() for p in b9.parameters()), "B14": sum(p.numel() for p in b14.parameters()),
              "base": sum(p.numel() for p in vits[3]["base"].parameters()),
              "specialist": sum(p.numel() for p in vits[3]["ET"].parameters())}
    metrics = {(seed, tier): DiceMetric(include_background=True, reduction="mean_batch") for seed in SEEDS for tier in TIERS}
    times = {k: [] for k in ("B9*", "B14", "base", "specialist")}
    per_case, worst = [], {}
    with torch.inference_mode():
        for index, (case, image, label) in enumerate(validation_loader()):
            truth = label.bool().cuda(); batch = image[None].cuda()

            def timed(key, fn):
                torch.cuda.synchronize(); t = time.perf_counter(); value = fn(); torch.cuda.synchronize()
                if index >= 2:
                    times[key].append(time.perf_counter() - t)
                return value

            p9 = timed("B9*", lambda: cnn_probabilities(b9, batch)); p14 = timed("B14", lambda: cnn_probabilities(b14, batch)[0])
            row = {"case_ID": case, **{f"{r}_volume": int(truth[i].sum()) for i, r in enumerate(REGIONS)}}
            for seed in SEEDS:
                base = timed("base", lambda: vit_probabilities(vits[seed]["base"], image))
                spec = {r: timed("specialist", lambda r=r: vit_probabilities(vits[seed][r], image)[0]) for r in REGIONS}
                spatial = {tuple(p9.shape[1:]), tuple(base.shape[1:]), tuple(truth.shape[1:]), tuple(p14.shape),
                           *(tuple(s.shape) for s in spec.values())}
                if len(spatial) != 1 or p9.shape[0] != 3 or base.shape[0] != 3:
                    raise RuntimeError(f"{case}: member maps are not in one voxel space")
                # every ViT member alone must match its recorded per-case Dice on this scan
                members = [("base", r, base[i] >= THRESHOLD, i) for i, r in enumerate(REGIONS)]
                members += [(r, r, spec[r] >= THRESHOLD, i) for i, r in enumerate(REGIONS)]
                for member, region, mask, i in members:
                    value, reference = case_dice(mask, truth[i]), recorded[(seed, member, region)][case]
                    if np.isnan(value) and np.isnan(reference):
                        continue
                    difference = abs(value - reference) if np.isfinite(value) and np.isfinite(reference) else float("inf")
                    key = f"seed {seed} {member} {region}"
                    worst[key] = max(worst.get(key, 0.0), difference)
                    if difference > PER_SCAN_TOLERANCE:
                        raise RuntimeError(f"{case}: {key} Dice {value:.6f} vs recorded {reference:.6f}; aborting")
                for tier, masks in tier_masks(p9, p14, base, spec).items():
                    metrics[(seed, tier)](y_pred=masks[None], y=truth[None])
                    for i, region in enumerate(REGIONS):
                        row[f"seed{seed} | {tier} | {region}"] = case_dice(masks[i], truth[i])
            per_case.append(row)
            if (index + 1) % 25 == 0:
                print(f"{index + 1}/204 scans", flush=True)
    if integrity() != before:
        raise RuntimeError("CNN checkpoint hashes changed")

    scores = {}
    for (seed, tier), metric in metrics.items():
        values = metric.aggregate().cpu().tolist()
        scores.setdefault(tier, {})[seed] = {**dict(zip(REGIONS, values)), "Mean": float(np.mean(values))}
    b21_base = json.loads((RESULTS / run_names[3]["base"] / "summary.json").read_text())
    b22 = json.loads(B22_SUMMARY.read_text())["table"]["B22 (primary)"]
    reproduction = {f"{tier} {r}": {"recomputed": scores[tier][3][r], "recorded": ref[r], "abs_error": abs(scores[tier][3][r] - ref[r])}
                    for tier, ref in ((TIERS[0], b21_base), (TIERS[2], b22)) for r in REGIONS}
    if any(v["abs_error"] > AGGREGATE_TOLERANCE for v in reproduction.values()):
        raise RuntimeError(f"seed-3 reproduction failed: {reproduction}")

    gpu = {}
    for seed, names in run_names.items():
        base_h = json.loads((RESULTS / names["base"] / "summary.json").read_text())["gpu_hours"]
        spec_h = sum(json.loads((RESULTS / names[r] / "summary.json").read_text())["gpu_hours"] for r in REGIONS)
        gpu[seed] = {TIERS[0]: base_h, TIERS[1]: base_h, TIERS[2]: base_h + spec_h}
    t = {k: float(np.mean(v)) for k, v in times.items()}
    cost = {TIERS[0]: {"params": params["base"], "s_per_scan": t["base"]},
            TIERS[1]: {"params": params["B9*"] + params["base"], "s_per_scan": t["B9*"] + t["base"]},
            TIERS[2]: {"params": params["B9*"] + params["B14"] + 3 * params["specialist"],
                       "s_per_scan": t["B9*"] + t["B14"] + 3 * t["specialist"]}}
    for tier in TIERS:
        cost[tier]["training_gpu_hours"] = mean_std([gpu[s][tier] for s in SEEDS])
    stats = {tier: {k: mean_std([scores[tier][s][k] for s in SEEDS]) for k in (*REGIONS, "Mean")} for tier in TIERS}

    with (OUT / "per_case_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_case[0])); writer.writeheader(); writer.writerows(per_case)
    (OUT / "summary.json").write_text(json.dumps({
        "status": "completed", "seeds": SEEDS, "runs": run_names, "scores": scores, "mean_std": stats, "cost": cost,
        "member_seconds_per_scan": t, "params": params, "seed3_reproduction": reproduction,
        "per_scan_member_check": {"tolerance": PER_SCAN_TOLERANCE, "worst": worst}, "cnn_hashes_unchanged": True,
        "validation_scans": len(per_case), "test_scans_accessed": 0}, indent=2, default=float) + "\n")

    fmt = lambda m: f"{m['mean']:.4f} ± {m['std']:.4f}"
    lines = ["# B23 — seed replicates and cost tiers (validation)", "",
             "Seeds 3 (existing B21/B22), 4 and 5; identical recipe. Validation, 204 scans; Dice over scans with a non-empty "
             "reference. Mean ± sample std over the 3 seeds. Test scans accessed: 0.", "",
             "| Tier | ET | TC | WT | Mean | Params | s/scan (1 × H100) | Training GPU-h |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for tier in TIERS:
        s, c = stats[tier], cost[tier]
        lines.append(f"| {tier} | {fmt(s['ET'])} | {fmt(s['TC'])} | {fmt(s['WT'])} | {fmt(s['Mean'])} | {c['params'] / 1e6:.2f} M | "
                     f"{c['s_per_scan']:.2f} | {c['training_gpu_hours']['mean']:.2f} ± {c['training_gpu_hours']['std']:.2f} |")
    lines += ["", "Reference (fixed, no seeds): B16 0.8993 / 0.9216 / 0.9218, mean 0.9142.", "",
              "Training GPU-hours count new ViT training only (B9* and B14 are reused): tier (b) trains the same base as (a); "
              "(c) adds the three specialists.", "", "## Per seed", "", "| Tier | Seed | ET | TC | WT | Mean |", "|---|---:|---:|---:|---:|---:|"]
    for tier in TIERS:
        for seed in SEEDS:
            s = scores[tier][seed]
            lines.append(f"| {tier} | {seed} | {s['ET']:.4f} | {s['TC']:.4f} | {s['WT']:.4f} | {s['Mean']:.4f} |")
    lines += ["", "Checks: every ViT member alone matched its recorded per-case Dice on all 204 scans (largest difference "
              f"{max(worst.values()):.5f}); seed 3 tiers (a) and (c) reproduce the recorded B21 base and B22 scores (largest "
              f"difference {max(v['abs_error'] for v in reproduction.values()):.1e}); CNN checkpoint hashes unchanged."]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
