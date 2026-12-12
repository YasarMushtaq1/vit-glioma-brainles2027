"""ONE-SHOT, PRE-DECLARED B23 test evaluation (results/proposed_method/b23_seed_replicates/predeclaration.md).
Authorised once by the project owner after seeing the B23 validation report.

  python experiments/evaluate_b23_test.py

Scored on the 255 held-out GLI test scans:
  tiers (a) ViT base alone, (b) 1/2 B9* + 1/2 ViT base, (c) B22 for seeds 4 and 5; tier (b) for seed 3.
  Seed 3 tiers (a) and (c) are taken from the existing one-shot b22_test run (not re-scored).
  B16 (reference row) is recomputed and must equal the b22_test value within 1e-4, which proves the pipeline is identical.
Tier definitions, threshold 0.5 and metric (DiceMetric(include_background=True, reduction="mean_batch"), empty references
ignored) are exactly those of the B23 validation run. Mean ± sample std (ddof 1) across seeds 3, 4, 5. Nothing is selected.

Safeguards (as b22_test): config.json with every checkpoint and script SHA-256 is written before any test scan is read;
8 validation scans go through the exact test pipeline and must match their recorded B23 validation per-case Dice within
2e-3; a lock file (taken after the setup checks) makes the run happen once; checkpoint hashes are checked before and after;
no score is printed until all 255 scans are done; test volumes are transformed in memory and never cached.
"""
from __future__ import annotations

import csv
import json
import os
import platform
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from monai.metrics import DiceMetric

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.evaluate_b22_test import loader, manifest, sha256, write_json  # noqa: E402
from experiments.evaluate_b23_tiers import CKPTS, REGIONS, RESULTS, THRESHOLD, TIERS, load_vit, mean_std, runs, tier_masks  # noqa: E402
from src.proposed.cnn_members import cnn_probabilities, integrity, load_b14, load_b9star  # noqa: E402
from src.proposed.vit_seg_training import SPLIT_SHA, case_dice, vit_probabilities  # noqa: E402

SCORED = [(4, t) for t in TIERS] + [(5, t) for t in TIERS] + [(3, TIERS[1])]
SEEDS = (3, 4, 5)
B22_TEST = RESULTS / "b22_test/run_001/summary.json"
FROM_B22_TEST = {(3, TIERS[0]): "ViT base (no MAE)", (3, TIERS[2]): "B22"}
B23_VAL = RESULTS / "b23_seed_replicates/validation/per_case_metrics.csv"
B22_VAL = RESULTS / "b22_vit_cnn_fusion/run_001_nomae/per_case_metrics.csv"
OUT = RESULTS / "b23_seed_replicates/test"
CHECK_SCANS, CHECK_TOLERANCE, B16_TOLERANCE = 8, 2e-3, 1e-4


def row_name(seed: int, tier: str) -> str:
    return f"seed{seed} | {tier}"


def needed() -> dict[int, list[str]]:
    """seed -> ViT members to load (seed 3 needs only its base, for tier (b))."""
    return {3: ["base"], 4: ["base", *REGIONS], 5: ["base", *REGIONS]}


def predict(models: dict, case: str, image: torch.Tensor, truth_shape) -> dict[str, torch.Tensor]:
    batch = image[None].cuda()
    p9 = cnn_probabilities(models["b9"], batch); p14 = cnn_probabilities(models["b14"], batch)[0]
    out = {"B16": torch.stack([(.5 * p9[0] + .5 * p14) >= THRESHOLD, p9[1] >= THRESHOLD, p9[2] >= THRESHOLD])}
    for seed, members in needed().items():
        base = vit_probabilities(models[seed]["base"], image)
        spec = {r: vit_probabilities(models[seed][r], image)[0] for r in members if r != "base"}
        maps = [p9[0], p9[1], p9[2], p14, *base, *spec.values()]
        if len({tuple(m.shape) for m in maps} | {tuple(truth_shape)}) != 1:
            raise RuntimeError(f"{case}: member maps are not in one voxel space")
        if any(not torch.isfinite(m).all() or bool((m < 0).any()) or bool((m > 1).any()) for m in maps):
            raise RuntimeError(f"{case}: invalid probability map")
        if seed == 3:
            out[row_name(3, TIERS[1])] = (.5 * p9 + .5 * base) >= THRESHOLD
        else:
            for tier, masks in tier_masks(p9, p14, base, spec).items():
                out[row_name(seed, tier)] = masks
    return out


def pipeline_check(models: dict, emit) -> dict:
    """8 validation scans through the exact test pipeline must match their recorded B23 validation per-case Dice."""
    b23 = {r["case_ID"]: r for r in csv.DictReader(B23_VAL.open())}
    b22 = {r["case_ID"]: r for r in csv.DictReader(B22_VAL.open())}
    worst = 0.0
    for case, image, label in loader(manifest("val")[:CHECK_SCANS]):
        truth = label.bool().cuda(); masks = predict(models, case, image, truth.shape[1:])
        for name, mask in masks.items():
            for i, region in enumerate(REGIONS):
                if name == "B16":
                    reference = float(b22[case][f"{region} | {'B16 (champion)' if region == 'ET' else 'B9*'}"])
                else:
                    reference = float(b23[case][f"{name} | {region}"])
                value = case_dice(mask[i], truth[i])
                if np.isnan(value) and np.isnan(reference):
                    continue
                difference = abs(value - reference) if np.isfinite(value) and np.isfinite(reference) else float("inf")
                worst = max(worst, difference)
                if difference > CHECK_TOLERANCE:
                    raise RuntimeError(f"pipeline check failed on {case} {name} {region}: {value} vs {reference}")
    emit(f"pipeline check on {CHECK_SCANS} validation scans: PASS (max |diff| {worst:.5f})")
    return {"validation_scans": CHECK_SCANS, "tolerance": CHECK_TOLERANCE, "max_abs_diff": worst, "status": "PASS"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "attempt.lock").exists():
        raise SystemExit(f"{OUT / 'attempt.lock'} exists: the one-shot B23 test run was already attempted. "
                         "A rerun needs the owner's explicit decision (delete the lock by hand).")
    log = (OUT / "console.log").open("a")

    def emit(message: str):
        line = f"[{datetime.now():%H:%M:%S}] {message}"; print(line, flush=True); log.write(line + "\n"); log.flush()

    before = integrity()
    run_names = {seed: runs(seed) for seed in SEEDS}
    paths = {f"seed{s} {m}": CKPTS / run_names[s][m] / "best.pth" for s, members in needed().items() for m in members}
    hashes = {k: sha256(p) for k, p in paths.items()}
    b22_test = json.loads(B22_TEST.read_text())["scores"]
    test = manifest("test")
    if len(test) != 255:
        raise RuntimeError(f"expected 255 test scans, found {len(test)}")
    write_json(OUT / "config.json", {
        "experiment": "B23 one-shot pre-declared test evaluation: seed replicates and cost tiers",
        "authorised": "once, by the project owner, after the B23 validation report",
        "predeclaration": "results/proposed_method/b23_seed_replicates/predeclaration.md",
        "scored_here": [row_name(s, t) for s, t in SCORED] + ["B16 (reference, recomputed; must equal b22_test within 1e-4)"],
        "taken_from_b22_test": {row_name(s, t): v for (s, t), v in FROM_B22_TEST.items()},
        "tiers": {TIERS[0]: "ViT base, 3-channel output", TIERS[1]: "1/2 B9* + 1/2 ViT base on ET, TC, WT",
                  TIERS[2]: "ET 1/3 B9* + 1/3 B14 + 1/3 ViT-ET; TC 1/2 B9* + 1/2 ViT-TC; WT 1/2 B9* + 1/2 ViT-WT"},
        "threshold": THRESHOLD, "metric": "DiceMetric(include_background=True, reduction='mean_batch'); empty references ignored",
        "aggregation": "mean ± sample std (ddof 1) across seeds 3, 4, 5", "selection_from_test": False,
        "checkpoints_sha256": {"B9star": before[0], "B14": before[1], **hashes}, "runs": run_names,
        "script_sha256": sha256(Path(__file__)), "split_sha256": SPLIT_SHA, "test_scans": len(test),
        "test_volumes_cached_to_disk": False})

    models = {"b9": load_b9star(), "b14": load_b14(),
              **{s: {m: load_vit(run_names[s][m], 3 if m == "base" else 1) for m in members} for s, members in needed().items()}}
    with torch.inference_mode():
        check = pipeline_check(models, emit)
        try:  # the one attempt starts here: setup failures above do not consume it
            fd = os.open(OUT / "attempt.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise SystemExit("the one-shot B23 test run was already attempted")
        os.write(fd, datetime.now(timezone.utc).isoformat().encode()); os.close(fd)
        emit(f"test evaluation: {len(test)} scans (no scores shown until the end)")
        names = ["B16"] + [row_name(s, t) for s, t in SCORED]
        metrics = {n: DiceMetric(include_background=True, reduction="mean_batch") for n in names}
        per_case = []
        for index, (case, image, label) in enumerate(loader(test)):
            truth = label.bool().cuda(); masks = predict(models, case, image, truth.shape[1:])
            row = {"case_ID": case, **{f"{r}_volume": int(truth[i].sum()) for i, r in enumerate(REGIONS)}}
            for name in names:
                metrics[name](y_pred=masks[name][None], y=truth[None])
                for i, region in enumerate(REGIONS):
                    row[f"{name} | {region}"] = case_dice(masks[name][i], truth[i])
            per_case.append(row)
            if (index + 1) % 25 == 0:
                emit(f"{index + 1}/{len(test)} scans")
    if integrity() != before or any(sha256(p) != hashes[k] for k, p in paths.items()):
        raise RuntimeError("a checkpoint changed during the test run")

    computed = {}
    for name, metric in metrics.items():
        values = metric.aggregate().cpu().tolist(); computed[name] = {**dict(zip(REGIONS, values)), "Mean": float(np.mean(values))}
    b16_check = {k: abs(computed["B16"][k] - b22_test["B16"][k]) for k in (*REGIONS, "Mean")}
    b16_ok = max(b16_check.values()) <= B16_TOLERANCE
    scores = {tier: {} for tier in TIERS}
    for seed, tier in SCORED:
        scores[tier][seed] = computed[row_name(seed, tier)]
    for (seed, tier), source in FROM_B22_TEST.items():
        scores[tier][seed] = {k: b22_test[source][k] for k in (*REGIONS, "Mean")}
    stats = {tier: {k: mean_std([scores[tier][s][k] for s in SEEDS]) for k in (*REGIONS, "Mean")} for tier in TIERS}

    with (OUT / "per_case_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_case[0])); writer.writeheader(); writer.writerows(per_case)
    write_json(OUT / "provenance.json", {"created_utc": datetime.now(timezone.utc).isoformat(), "host": socket.gethostname(),
        "platform": platform.platform(), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
        "checkpoint_hashes_unchanged": True, "pipeline_check": check})
    write_json(OUT / "summary.json", {"status": "completed", "test_scans": len(per_case), "scores": scores, "mean_std": stats,
        "B16_reference": computed["B16"], "B16_matches_b22_test": {"abs_diff": b16_check, "tolerance": B16_TOLERANCE, "pass": b16_ok},
        "seed3_from_b22_test": {row_name(s, t): v for (s, t), v in FROM_B22_TEST.items()}, "pipeline_check": check,
        "selection_from_test": False})

    fmt = lambda m: f"{m['mean']:.4f} ± {m['std']:.4f}"
    b16 = computed["B16"]
    lines = ["# B23 — seed replicates and cost tiers (one-shot test)", "",
             f"Held-out GLI test split, {len(per_case)} scans, evaluated once as pre-declared (config.json). Mean ± sample std "
             "across seeds 3, 4, 5. Seed 3 tiers (a) and (c) come from the existing b22_test run. Nothing is selected from these results.", "",
             "| Tier | ET | TC | WT | Mean |", "|---|---:|---:|---:|---:|"]
    lines += [f"| {t} | {fmt(stats[t]['ET'])} | {fmt(stats[t]['TC'])} | {fmt(stats[t]['WT'])} | {fmt(stats[t]['Mean'])} |" for t in TIERS]
    lines += [f"| B16 (reference, no seeds) | {b16['ET']:.4f} | {b16['TC']:.4f} | {b16['WT']:.4f} | {b16['Mean']:.4f} |", "",
              "## Per seed", "", "| Tier | Seed | ET | TC | WT | Mean | Source |", "|---|---:|---:|---:|---:|---:|---|"]
    for tier in TIERS:
        for seed in SEEDS:
            s = scores[tier][seed]; source = "b22_test" if (seed, tier) in FROM_B22_TEST else "this run"
            lines.append(f"| {tier} | {seed} | {s['ET']:.4f} | {s['TC']:.4f} | {s['WT']:.4f} | {s['Mean']:.4f} | {source} |")
    lines += ["", f"Checks: pipeline check on {CHECK_SCANS} validation scans matched the recorded B23 per-case Dice "
              f"(max |diff| {check['max_abs_diff']:.5f}); B16 recomputed here vs b22_test: max |diff| {max(b16_check.values()):.1e} "
              f"({'PASS' if b16_ok else 'FAIL'}, tolerance {B16_TOLERANCE}); checkpoint SHA-256 unchanged before and after."]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    emit("\n".join(lines))


if __name__ == "__main__":
    main()
