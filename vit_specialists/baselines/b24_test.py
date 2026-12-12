"""ONE-SHOT, PRE-DECLARED B24 test evaluation (b24_predeclaration.md "Test"; plan: results/baselines/b24_test_plan.md).
Authorised once by the project owner (2026-12-06) after the STOP 2 validation table. b16 env.

  python baselines/b24_test.py setup            # refuses if the lock exists; records + config.json with every hash
  python baselines/b24_test.py members --set check|test   # GPU: every row's masks (+ truth and geometry checks)
  python baselines/b24_test.py score --set check|test     # CPU: standard Dice/HD95; check: vs recorded validation values
  python baselines/b24_test.py lock             # after the check passed: the one attempt starts (O_EXCL lock file)
  python baselines/b24_test.py assert-locked    # guard used by the job before any step that reads a test scan
  python baselines/b24_test.py report           # after the lesion-wise metric: tables, pre-declared Wilcoxon + Holm

Rows (test, 255 scans): nnunet_primary (= whole-scan selected, checkpoint_best), segmamba_primary (best_model),
segmamba_selected (epoch 1000), fusion_nnunet_vit_seed{3,4,5}, fusion_segmamba_vit_seed{3,4,5}, ours_b16,
ours_tier_{a,b,c}_seed{3,4,5}. Every row is built by the validated B24 code, imported unchanged:
  nnU-Net / SegMamba label maps -> our space: b24_score_val.prediction;  nnU-Net region probabilities:
  b24_fusion_val.nnunet_probabilities;  SegMamba region probabilities, label-map decoding and float16-tie check:
  b24_fusion_val_segmamba.segmamba_member;  ViT, B9*, B14 and tiers: evaluate_b23_tiers / cnn_members, as B23.
Only the prediction folders and the scan list differ from validation (the module-level folder constants are pointed at
this run's folders). Checks: ground truth = label branch of every scan (exact); decoded baseline probabilities = the
exported masks (0 voxels); check set (8 validation scans through this exact pipeline): every row's per-scan Dice within
2e-3 of its recorded validation value; test: our rows reproduce B22/B23 test per scan (2e-3) and overall (1e-4); CNN and
ViT checkpoint hashes unchanged. No score is printed before `report`. Nothing is selected from the test results.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
import sys
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BASE = ROOT / "baselines"
RUN = ROOT / "results/baselines/b24_test"
WORKDIR = BASE / "b24_test_tmp"  # prediction folders and records (records hold data paths; never published)
VAL = ROOT / "results/baselines/b24_val"
PM = ROOT / "results/proposed_method"
REGIONS = ("ET", "TC", "WT")
SEEDS = (3, 4, 5)
TIERS = ("(a) ViT base alone", "(b) B9* + ViT base", "(c) B22")
KEY = {TIERS[0]: "a", TIERS[1]: "b", TIERS[2]: "c"}
ROWS = (["nnunet_primary", "segmamba_primary", "segmamba_selected"]
        + [f"fusion_{b}_vit_seed{s}" for b in ("nnunet", "segmamba") for s in SEEDS]
        + ["ours_b16"] + [f"ours_tier_{k}_seed{s}" for k in "abc" for s in SEEDS])
CHECK_SCANS, PER_SCAN, AGGREGATE = 8, 2e-3, 1e-4
CHANNEL_SUFFIX = ("t1n", "t1c", "t2w", "t2f")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=float) + "\n")


def checkpoints() -> dict[str, Path]:
    nn = sorted((BASE / "nnunet/nnUNet_results").glob("Dataset240*/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_0/checkpoint_best.pth"))
    model = BASE / "segmamba/runs/run_001/model"
    best = sorted(model.glob("best_model_*.pt"))
    if len(nn) != 1 or len(best) != 1:
        raise SystemExit("checkpoint lookup is ambiguous")
    return {"nnunet_primary": nn[0], "segmamba_primary": best[0], "segmamba_selected": model / "b24_ckpt_ep1000.pt"}


def framework_records(records: list[dict]) -> list[dict]:
    """Manifest records -> {scan_id, t1n, t1c, t2w, t2f, seg} by file-name suffix (the frameworks' input format)."""
    out = []
    for r in records:
        entry = {"scan_id": r["scan_id"], "seg": str(r["label"])}
        for path in r["image"]:
            name = str(path).rsplit("-", 1)[1].replace(".nii.gz", "")
            entry[name] = str(path)
        if sorted(entry) != sorted(["scan_id", "seg", *CHANNEL_SUFFIX]) or not entry["seg"].endswith("-seg.nii.gz"):
            raise SystemExit(f"{r['scan_id']}: unexpected file names")
        out.append(entry)
    return out


def sets():
    from experiments.evaluate_b22_test import manifest
    test, val = manifest("test"), manifest("val")
    return {"check": val[:CHECK_SCANS], "test": test}


def setup():
    if (RUN / "attempt.lock").exists():
        raise SystemExit("the one-shot B24 test run was already attempted (lock exists)")
    from experiments.evaluate_b23_tiers import CKPTS, runs
    from src.proposed.cnn_members import integrity
    from src.proposed.vit_seg_training import SPLIT_SHA
    s = sets()
    ids = {k: [r["scan_id"] for r in v] for k, v in s.items()}
    trainval = {r["scan_id"] for r in json.loads((BASE / "splits/trainval_records.json").read_text())}
    if len(ids["test"]) != 255 or set(ids["test"]) & trainval or len(set(ids["test"])) != 255:
        raise SystemExit("test manifest is not 255 scans disjoint from train/val")
    for name, records in s.items():
        write_json(WORKDIR / f"{name}_records.json", framework_records(records))
    vit = {f"seed{s_} {m}": CKPTS / runs(s_)[m] / "best.pth" for s_ in SEEDS for m in ("base", *REGIONS)}
    code = ["baselines/b24_test.py", "baselines/nnunet/b24_test_nnunet.py", "baselines/segmamba/b24_test_segmamba.py",
            "baselines/segmamba/b24_segmamba_stage2.py", "baselines/segmamba/b24_segmamba_predict.py",
            "baselines/b24_score_val.py", "baselines/b24_fusion_val.py", "baselines/b24_fusion_val_segmamba.py",
            "baselines/b24_metrics.py", "baselines/b24_lesionwise.py", "experiments/evaluate_b23_tiers.py",
            "experiments/evaluate_b22_test.py", "slurm/b24_test.sbatch", "results/baselines/b24_test_plan.md",
            "results/baselines/b24_predeclaration.md"]
    b9, b14 = integrity()
    write_json(RUN / "config.json", {
        "experiment": "B24 one-shot pre-declared test evaluation", "authorised": "once, by the project owner, 2026-12-06",
        "predeclaration": "results/baselines/b24_predeclaration.md", "plan": "results/baselines/b24_test_plan.md",
        "rows": ROWS, "nnunet_selected": "same as nnunet_primary (validation selection chose checkpoint_best)",
        "metrics": ["standard Dice and HD95 (B24 evaluator)", "official BraTS 2023 GLI lesion-wise Dice and HD95"],
        "tests": "3 Wilcoxon families with Holm, as pre-declared", "selection_from_test": False,
        "split_sha256": SPLIT_SHA, "test_scans": len(ids["test"]), "check_scans": ids["check"],
        "checkpoints_sha256": {**{k: sha256(p) for k, p in checkpoints().items()}, "B9star": b9, "B14": b14,
                               **{k: sha256(p) for k, p in vit.items()}},
        "code_sha256": {c: sha256(ROOT / c) for c in code}, "created_utc": datetime.now(timezone.utc).isoformat()})
    print(f"setup done: {len(ids['test'])} test scans, {len(ids['check'])} check scans; config.json written", flush=True)


def members(which: str):
    import torch
    import baselines.b24_fusion_val as fv
    import baselines.b24_fusion_val_segmamba as fs
    from baselines.b24_metrics import pack, regions_from_labelmap
    from baselines.b24_score_val import prediction
    from experiments.evaluate_b22_test import loader
    from experiments.evaluate_b23_tiers import load_vit, runs, tier_masks
    from src.proposed.cnn_members import cnn_probabilities, integrity, load_b14, load_b9star
    from src.proposed.vit_seg_training import vit_probabilities
    if which == "test":
        assert_locked()
    folders = {k: WORKDIR / which / k for k in ("nnunet_primary", "segmamba_primary", "segmamba_selected")}
    fv.PRIMARY["nnunet"] = folders["nnunet_primary"]   # the module reads these at call time
    fs.PRIMARY = folders["segmamba_primary"]
    out = RUN / which
    for row in ROWS:
        (out / row / "masks").mkdir(parents=True, exist_ok=True)
    before = integrity()
    b9, b14 = load_b9star(), load_b14()
    vits = {s: {"base": load_vit(runs(s)["base"], 3), **{r: load_vit(runs(s)[r], 1) for r in REGIONS}} for s in SEEDS}
    records = sets()[which]
    ties_all = []
    with torch.inference_mode():
        for index, (case, image, label) in enumerate(loader(records)):
            truth = label.bool()
            seg = next(r["label"] for r in records if r["scan_id"] == case)
            if not torch.equal(regions_from_labelmap(seg), truth):
                raise RuntimeError(f"{case}: label branch differs from the evaluator ground truth")
            masks = {"nnunet_primary": prediction(folders["nnunet_primary"] / f"{case}.nii.gz", "nnunet"),
                     "segmamba_primary": prediction(folders["segmamba_primary"] / f"{case}.nii.gz", "brats"),
                     "segmamba_selected": prediction(folders["segmamba_selected"] / f"{case}.nii.gz", "brats")}
            p_nn = fv.nnunet_probabilities(case)
            if not torch.equal(fv.nnunet_decoded(p_nn), masks["nnunet_primary"]):
                raise RuntimeError(f"{case}: nnU-Net probabilities do not decode to its exported masks")
            p_sm, sm_decoded, ties, _ = fs.segmamba_member(case)
            if not torch.equal(sm_decoded, masks["segmamba_primary"]):
                raise RuntimeError(f"{case}: SegMamba label-map decoding differs from its scored masks")
            ties_all += ties
            for name, m in [("nnunet", p_nn), ("segmamba", p_sm)] + [(k, v) for k, v in masks.items()]:
                if tuple(m.shape) != tuple(truth.shape):
                    raise RuntimeError(f"{case}: {name} shape {tuple(m.shape)} vs truth {tuple(truth.shape)}")
            p_nn, p_sm, batch = p_nn.cuda(), p_sm.cuda(), image[None].cuda()
            p9, p14 = cnn_probabilities(b9, batch), cnn_probabilities(b14, batch)[0]
            masks["ours_b16"] = torch.stack([((p9[0] + p14) / 2) >= 0.5, p9[1] >= 0.5, p9[2] >= 0.5])
            for s in SEEDS:
                base = vit_probabilities(vits[s]["base"], image)
                spec = {r: vit_probabilities(vits[s][r], image)[0] for r in REGIONS}
                masks[f"fusion_nnunet_vit_seed{s}"] = (.5 * p_nn + .5 * base) >= 0.5
                masks[f"fusion_segmamba_vit_seed{s}"] = (.5 * p_sm + .5 * base) >= 0.5
                for tier, m in tier_masks(p9, p14, base, spec).items():
                    masks[f"ours_tier_{KEY[tier]}_seed{s}"] = m
            t = pack(truth)
            for row in ROWS:
                p = pack(masks[row].cpu())
                np.savez_compressed(out / row / "masks" / f"{case}.npz", truth__shape=t["shape"], truth__bits=t["bits"],
                                    pred__shape=p["shape"], pred__bits=p["bits"])
            if (index + 1) % 25 == 0:
                print(f"{which}: {index + 1}/{len(records)} scans", flush=True)
    if integrity() != before:
        raise RuntimeError("CNN checkpoint hashes changed")
    write_json(out / "members_checks.json", {"scans": len(records), "truth_label_branch": "all equal",
               "nnunet_decoding": "0 voxels differ on every scan", "segmamba_label_map_decoding": "0 voxels differ",
               "segmamba_float16_ties": ties_all, "cnn_hashes_unchanged": True})
    print(f"{which}: masks written for {len(records)} scans and {len(ROWS)} rows", flush=True)


def references(which: str) -> dict:
    """row -> case -> region -> recorded Dice (check: B24 validation per_scan.csv; test: B22/B23 test, ours only)."""
    if which == "check":
        return {row: {r["case"]: {g: float(r[f"{g}_Dice"]) for g in REGIONS} for r in csv.DictReader((VAL / row / "per_scan.csv").open())}
                for row in ROWS}
    b23 = {r["case_ID"]: r for r in csv.DictReader((PM / "b23_seed_replicates/test/per_case_metrics.csv").open())}
    b22 = {r["case_ID"]: r for r in csv.DictReader((PM / "b22_test/run_001/per_case_metrics.csv").open())}
    ref = {"ours_b16": {c: {g: float(v[f"B16 | {g}"]) for g in REGIONS} for c, v in b23.items()}}
    for tier, k in KEY.items():
        for s in SEEDS:
            if s == 3 and k != "b":
                col = "ViT base (no MAE)" if k == "a" else "B22"
                ref[f"ours_tier_{k}_seed{s}"] = {c: {g: float(v[f"{g} | {col}"]) for g in REGIONS} for c, v in b22.items()}
            else:
                ref[f"ours_tier_{k}_seed{s}"] = {c: {g: float(v[f"seed{s} | {tier} | {g}"]) for g in REGIONS} for c, v in b23.items()}
    return ref


def close(value: float, reference: float, tolerance: float) -> float:
    if np.isnan(value) and np.isnan(reference):
        return 0.0
    return abs(value - reference) if np.isfinite(value) and np.isfinite(reference) else float("inf")


def score(which: str):
    from baselines.b24_fusion_val import _score
    from baselines.b24_metrics import aggregate
    if which == "test":
        assert_locked()
    ids = [r["scan_id"] for r in sets()[which]]
    ref, worst, out = references(which), {}, RUN / which
    for row in ROWS:
        with get_context("spawn").Pool(24) as pool:
            rows = pool.map(_score, [(c, str(out / row / "masks" / f"{c}.npz")) for c in ids], chunksize=2)
        with open(out / row / "per_scan.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        summary = aggregate(rows); summary.update({"row": row, "scans": len(rows), "set": which})
        write_json(out / row / "summary.json", summary)
        if row in ref:
            diffs = [close(r[f"{g}_Dice"], ref[row][r["case"]][g], PER_SCAN) for r in rows for g in REGIONS]
            worst[row] = max(diffs)
            if worst[row] > PER_SCAN:
                raise SystemExit(f"{which}: {row} does not reproduce its recorded per-scan Dice (tolerance {PER_SCAN})")
    checks = {"per_scan_tolerance": PER_SCAN, "worst_per_scan": worst}
    if which == "test":  # aggregate reproduction of B22/B23 test (pre-declared: our numbers must reproduce)
        b23 = json.loads((PM / "b23_seed_replicates/test/summary.json").read_text())
        agg = {}
        for row in [r for r in ROWS if r.startswith("ours_")]:
            mine = json.loads((out / row / "summary.json").read_text())
            if row == "ours_b16":
                recorded = b23["B16_reference"]
            else:
                tier = next(t for t, k in KEY.items() if k == row.split("_")[2])
                recorded = b23["scores"][tier][row.split("seed")[1]]
            agg[row] = max(abs(mine[f"{g}_Dice"] - recorded[g]) for g in REGIONS)
        checks["aggregate_tolerance"], checks["worst_aggregate"] = AGGREGATE, agg
        if max(agg.values()) > AGGREGATE:
            raise SystemExit("test: our rows do not reproduce the recorded B22/B23 test values")
    write_json(out / "score_checks.json", checks)
    if which == "check":
        write_json(RUN / "check_passed.json", {**checks, "scans": ids, "utc": datetime.now(timezone.utc).isoformat()})
        print(f"pipeline check PASSED on {len(ids)} validation scans: worst per-scan difference {max(worst.values()):.2e}", flush=True)
    else:
        print("test scoring done; reproduction checks passed (scores are shown only by `report`)", flush=True)


def lock():
    if not (RUN / "check_passed.json").exists():
        raise SystemExit("pipeline check has not passed")
    config = json.loads((RUN / "config.json").read_text())
    changed = [c for c, h in config["code_sha256"].items() if sha256(ROOT / c) != h]
    if changed:
        raise SystemExit(f"code changed since setup: {changed}")
    try:
        fd = os.open(RUN / "attempt.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit("the one-shot B24 test run was already attempted")
    os.write(fd, datetime.now(timezone.utc).isoformat().encode()); os.close(fd)
    print("lock taken: the one B24 test attempt starts now", flush=True)


def assert_locked():
    if not (RUN / "attempt.lock").exists() or not (RUN / "check_passed.json").exists():
        raise SystemExit("refusing to read test scans: no lock / no passed pipeline check")


def holm(p: list[float]) -> list[float]:
    order = sorted(range(len(p)), key=lambda i: p[i]); m = len(p); adj = [0.0] * m; running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i])); adj[i] = running
    return adj


def report():
    from scipy.stats import wilcoxon
    assert_locked()
    out = RUN / "test"
    per = {row: {r["case"]: r for r in csv.DictReader((out / row / "per_scan.csv").open())} for row in ROWS}
    lw = {row: {r["case_ID"]: r for r in csv.DictReader((out / row / "lesionwise.csv").open())} for row in ROWS}
    if any(len(v) != 255 for v in list(per.values()) + list(lw.values())):
        raise SystemExit("not every row has 255 per-scan and lesion-wise rows")
    ids = sorted(per["nnunet_primary"])
    groups = {"nnU-Net primary": ["nnunet_primary"], "SegMamba primary": ["segmamba_primary"],
              "SegMamba selected (epoch 1000)": ["segmamba_selected"],
              "nnU-Net + ViT": [f"fusion_nnunet_vit_seed{s}" for s in SEEDS],
              "SegMamba + ViT": [f"fusion_segmamba_vit_seed{s}" for s in SEEDS], "B16": ["ours_b16"],
              **{f"Tier ({k})": [f"ours_tier_{k}_seed{s}" for s in SEEDS] for k in "abc"}}
    table = {}
    for name, rows in groups.items():
        entry = {}
        for g in REGIONS:
            std = [json.loads((out / r / "summary.json").read_text())[f"{g}_Dice"] for r in rows]
            hd = [json.loads((out / r / "summary.json").read_text())[f"{g}_HD95"] for r in rows]
            lwd = [statistics.fmean(float(lw[r][c][f"{g}_LW_Dice"]) for c in ids) for r in rows]
            lwh = [statistics.fmean(float(lw[r][c][f"{g}_LW_HD95"]) for c in ids) for r in rows]
            for key, values in ((f"{g}_Dice", std), (f"{g}_HD95", hd), (f"{g}_LW_Dice", lwd), (f"{g}_LW_HD95", lwh)):
                entry[key] = {"mean": statistics.fmean(values), "std": statistics.stdev(values) if len(values) > 1 else None,
                              "per_seed": values if len(values) > 1 else None}
        for key in ("Dice", "LW_Dice"):
            per_seed = [statistics.fmean(json.loads((out / r / "summary.json").read_text())[f"{g}_Dice"] for g in REGIONS)
                        if key == "Dice" else statistics.fmean(statistics.fmean(float(lw[r][c][f"{g}_LW_Dice"]) for c in ids) for g in REGIONS)
                        for r in rows]
            entry[f"Mean_{key}"] = {"mean": statistics.fmean(per_seed), "std": statistics.stdev(per_seed) if len(per_seed) > 1 else None,
                                    "per_seed": per_seed if len(per_seed) > 1 else None}
        table[name] = entry

    def scan_dice(name: str, case: str, g: str) -> float:  # seeded rows enter as the per-scan mean over seeds
        return statistics.fmean(float(per[r][case][f"{g}_Dice"]) for r in groups[name])

    families = {
        "1: ours vs baselines": [(a, b) for a in ("Tier (b)", "Tier (c)") for b in ("nnU-Net primary", "SegMamba primary")],
        "2: fusion vs its baseline": [("nnU-Net + ViT", "nnU-Net primary"), ("SegMamba + ViT", "SegMamba primary")],
        "3: fusion vs ours": [(a, b) for a in ("nnU-Net + ViT", "SegMamba + ViT") for b in ("Tier (b)", "Tier (c)")]}
    tests = {}
    for family, pairs in families.items():
        rows_ = []
        for a, b in pairs:
            for g in REGIONS:
                cases = [c for c in ids if int(per["nnunet_primary"][c][f"{g}_volume"]) > 0]
                x = [scan_dice(a, c, g) for c in cases]; y = [scan_dice(b, c, g) for c in cases]
                d = [u - v for u, v in zip(x, y)]
                p = float(wilcoxon(x, y).pvalue) if any(d) else 1.0
                rows_.append({"a": a, "b": b, "region": g, "scans": len(cases), "median_difference": statistics.median(d),
                              "mean_difference": statistics.fmean(d), "p_raw": p})
        for r, adj in zip(rows_, holm([r["p_raw"] for r in rows_])):
            r["p_holm"] = adj
        tests[family] = rows_
    write_json(out.parent / "summary.json", {"status": "completed", "test_scans": 255, "table": table, "tests": tests,
                                              "selection_from_test": False})
    fmt = lambda e, d=4: f"{e['mean']:.{d}f}" + (f" ± {e['std']:.{d}f}" if e["std"] is not None else "")
    lines = ["# B24 one-shot test (255 scans), pre-declared", "",
             "| Row | ET | TC | WT | Mean Dice | LW ET | LW TC | LW WT | Mean LW Dice |", "|---|---|---|---|---|---|---|---|---|"]
    for name, e in table.items():
        lines.append(f"| {name} | " + " | ".join(fmt(e[k]) for k in ("ET_Dice", "TC_Dice", "WT_Dice", "Mean_Dice", "ET_LW_Dice",
                                                                    "TC_LW_Dice", "WT_LW_Dice", "Mean_LW_Dice")) + " |")
    for family, rows_ in tests.items():
        lines += ["", f"**Family {family}** (Wilcoxon, standard Dice, Holm within family)", "",
                  "| A | B | Region | Median diff (A − B) | p raw | p Holm |", "|---|---|---|---|---|---|"]
        lines += [f"| {r['a']} | {r['b']} | {r['region']} | {r['median_difference']:+.4f} | {r['p_raw']:.3g} | {r['p_holm']:.3g} |" for r in rows_]
    checks = json.loads((out / "score_checks.json").read_text())
    lines += ["", f"Checks: our rows reproduce B22/B23 test (worst per-scan {max(checks['worst_per_scan'].values()):.1e}, "
              f"worst aggregate {max(checks['worst_aggregate'].values()):.1e}); pipeline check passed on {CHECK_SCANS} validation scans."]
    (out.parent / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("setup", "members", "score", "lock", "assert-locked", "report"))
    parser.add_argument("--set", choices=("check", "test"), default="check")
    args = parser.parse_args()
    {"setup": setup, "lock": lock, "assert-locked": assert_locked, "report": report}.get(args.stage, lambda: None)()
    if args.stage == "members":
        members(args.set)
    elif args.stage == "score":
        score(args.set)


if __name__ == "__main__":
    main()
