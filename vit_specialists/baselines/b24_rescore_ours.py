"""B24 Stage 2 (addendum 09): rescore our frozen models on the 204 validation scans with HD95 and the official lesion-wise
metric (b16 env, 1 GPU). A new metric on frozen models, not a model change. Validation only.

  source ~/vit_specialists/env.sh && python baselines/b24_rescore_ours.py [--workers 24]

Rows (results/baselines/b24_val/<row>/: per_scan.csv, summary.json, masks/ for the lesion-wise stage):
  ours_b16                   B16: ET = (B9* + B14)/2 >= 0.5, TC and WT = B9* >= 0.5
  ours_tier_{a,b,c}_seed{3,4,5}  B23 tiers, built with experiments/evaluate_b23_tiers.tier_masks (imported unchanged)
Members are loaded and run exactly as in B23 (imported: load_vit, runs, cnn_probabilities, load_b9star, load_b14).
Reproduction (pre-declaration): standard Dice must match the recorded values within 2e-3 per scan and 1e-4 overall
  tiers: results/proposed_method/b23_seed_replicates/validation (per_case_metrics.csv, summary.json scores)
  B16:  ET per scan from b16_champion .../b16_b9star_b14_ensemble/run_001/per_case_metrics.csv (B16_Dice); aggregate
        ET/TC/WT from results/proposed_method/b22_vit_cnn_fusion/run_001_nomae/summary.json table "B16 (champion)".
Also: ground truth hashed against truth_check.json; CNN checkpoint hashes before = after. Abort on the first failure.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from monai.metrics import DiceMetric

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src  # noqa: E402
from baselines.b24_fusion_val import _score  # noqa: E402  (addendum 08 scorer: Dice + HD95 from packed masks)
from baselines.b24_metrics import REGIONS, aggregate, case_dice, pack  # noqa: E402
from experiments.evaluate_b23_tiers import SEEDS, TIERS, load_vit, runs, tier_masks  # noqa: E402
from src.proposed.cnn_members import cnn_probabilities, integrity, load_b14, load_b9star  # noqa: E402
from src.proposed.vit_seg_training import split_ids, validation_loader, vit_probabilities  # noqa: E402

OUT = ROOT / "results/baselines/b24_val"
B23V = ROOT / "results/proposed_method/b23_seed_replicates/validation"
B22 = ROOT / "results/proposed_method/b22_vit_cnn_fusion/run_001_nomae/summary.json"
B16_PER_CASE = src.B16_ROOT / "results/proposed_method/b16_b9star_b14_ensemble/run_001/per_case_metrics.csv"
KEY = {TIERS[0]: "a", TIERS[1]: "b", TIERS[2]: "c"}
PER_SCAN, AGGREGATE = 2e-3, 1e-4


def check(value, reference, what):
    if np.isnan(value) and np.isnan(reference):
        return 0.0
    diff = abs(value - reference) if np.isfinite(value) and np.isfinite(reference) else float("inf")
    if diff > PER_SCAN:
        raise RuntimeError(f"{what}: {value:.6f} vs recorded {reference:.6f}")
    return diff


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    ids = split_ids("val")
    truth_check = json.loads((OUT / "truth_check.json").read_text())
    recorded = {r["case_ID"]: r for r in csv.DictReader((B23V / "per_case_metrics.csv").open())}
    b16_et = {r["case_ID"]: float(r["B16_Dice"]) for r in csv.DictReader(B16_PER_CASE.open())}
    rows_names = ["ours_b16"] + [f"ours_tier_{KEY[t]}_seed{s}" for t in TIERS for s in SEEDS]
    for name in rows_names:
        (OUT / name / "masks").mkdir(parents=True, exist_ok=True)
    before = integrity()
    b9, b14 = load_b9star(), load_b14()
    vits = {s: {"base": load_vit(runs(s)["base"], 3), **{r: load_vit(runs(s)[r], 1) for r in REGIONS}} for s in SEEDS}
    metrics = {n: DiceMetric(include_background=True, reduction="mean_batch") for n in rows_names}
    worst = {n: 0.0 for n in rows_names}
    with torch.inference_mode():
        for index, (case, image, label) in enumerate(validation_loader()):
            truth = label.bool()
            if hashlib.sha256(pack(truth)["bits"].tobytes()).hexdigest() != truth_check["truth_sha256"][case]:
                raise RuntimeError(f"{case}: ground truth differs from the truth check")
            truth_gpu, batch = truth.cuda(), image[None].cuda()
            p9, p14 = cnn_probabilities(b9, batch), cnn_probabilities(b14, batch)[0]
            masks = {"ours_b16": torch.stack([((p9[0] + p14) / 2) >= 0.5, p9[1] >= 0.5, p9[2] >= 0.5])}
            for seed in SEEDS:
                base = vit_probabilities(vits[seed]["base"], image)
                spec = {r: vit_probabilities(vits[seed][r], image)[0] for r in REGIONS}
                for tier, m in tier_masks(p9, p14, base, spec).items():
                    masks[f"ours_tier_{KEY[tier]}_seed{seed}"] = m
            for name, m in masks.items():
                metrics[name](y_pred=m[None], y=truth_gpu[None])
                for i, region in enumerate(REGIONS):
                    value = case_dice(m[i], truth_gpu[i])
                    if name == "ours_b16":
                        if region == "ET":
                            worst[name] = max(worst[name], check(value, b16_et[case], f"{case} B16 ET"))
                    else:
                        tier_key, seed_tag = name.split("_")[2], name.split("seed")[1]
                        tier = next(t for t, k in KEY.items() if k == tier_key)
                        ref = float(recorded[case][f"seed{seed_tag} | {tier} | {region}"])
                        worst[name] = max(worst[name], check(value, ref, f"{case} {name} {region}"))
                t, p = pack(truth), pack(m.cpu())
                np.savez_compressed(OUT / name / "masks" / f"{case}.npz", truth__shape=t["shape"], truth__bits=t["bits"],
                                    pred__shape=p["shape"], pred__bits=p["bits"])
            if (index + 1) % 25 == 0:
                print(f"{index + 1}/204 scans", flush=True)
    if integrity() != before:
        raise RuntimeError("CNN checkpoint hashes changed")
    scores_b23 = json.loads((B23V / "summary.json").read_text())["scores"]
    b16_ref = json.loads(B22.read_text())["table"]["B16 (champion)"]
    reproduction = {}
    for name, metric in metrics.items():
        values = dict(zip(REGIONS, metric.aggregate().cpu().tolist()))
        if name == "ours_b16":
            ref = b16_ref
        else:
            tier = next(t for t, k in KEY.items() if k == name.split("_")[2])
            ref = scores_b23[tier][name.split("seed")[1]]
        for r in REGIONS:
            reproduction[f"{name} {r}"] = {"recomputed": values[r], "recorded": ref[r], "abs_error": abs(values[r] - ref[r])}
    if any(v["abs_error"] > AGGREGATE for v in reproduction.values()):
        raise RuntimeError(f"aggregate reproduction failed: {[k for k, v in reproduction.items() if v['abs_error'] > AGGREGATE]}")
    (OUT / "ours_rescore_checks.json").write_text(json.dumps({
        "per_scan_tolerance": PER_SCAN, "aggregate_tolerance": AGGREGATE, "worst_per_scan": worst, "aggregate": reproduction,
        "cnn_hashes_unchanged": True, "validation_scans": len(ids), "test_scans_accessed": 0}, indent=2) + "\n")
    print(f"reproduction passed: worst per-scan {max(worst.values()):.2e}, worst aggregate "
          f"{max(v['abs_error'] for v in reproduction.values()):.1e}", flush=True)
    context = get_context("spawn")
    for name in rows_names:
        with context.Pool(args.workers) as pool:
            rows = pool.map(_score, [(c, str(OUT / name / "masks" / f"{c}.npz")) for c in ids], chunksize=2)
        with open(OUT / name / "per_scan.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        summary = aggregate(rows); summary.update({"row": name, "scans": len(rows), "dice_only": False})
        (OUT / name / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(name, json.dumps({k: round(v, 4) for k, v in summary.items() if isinstance(v, float)}), flush=True)


if __name__ == "__main__":
    main()
