"""B22: fixed-weight fusion of the CNN champion's members with the B21 ViT specialists (inference only).

  python experiments/evaluate_b22_vit_cnn_fusion.py --base nomae

Pre-declared in the brief (stage 4), nothing tuned on validation, threshold 0.5 on averaged probabilities:
  ET = 1/3 B9*_ET + 1/3 B14 + 1/3 ViT-ET      TC = 1/2 B9*_TC + 1/2 ViT-TC      WT = 1/2 B9*_WT + 1/2 ViT-WT
Secondary rows, also fixed in advance and not used to pick a winner: ET = 1/2 B9* + 1/2 ViT-ET, and
ET = 1/2 B16 + 1/2 ViT-ET (= 1/4 B9* + 1/4 B14 + 1/2 ViT-ET).
Adoption rule: primary ET > 0.8993 and TC >= 0.9216 and WT >= 0.9218.
The ViT specialists come from the stage-2 base chosen by the base-selection rule; while that rule is
pending (or for the base it did not choose) the result is labelled accordingly and cannot be adopted.
ET diagnostics reuse the B16 evaluator's accumulator (precision, recall, FP/FN, Surface Dice @2 mm, HD95,
small/medium/large strata). CNN checkpoint SHA-256 checked before and after. Every member alone (B9* ET/TC/WT,
B14, B16, and each ViT specialist) must reproduce its recorded validation score within 1e-4 or the run aborts:
an axis swap or flip of any member against the labels would break its score. Before that, each member's Dice on
every scan is compared with its recorded per-case CSV as the scan completes, and the run aborts on the first scan
off by more than 2e-3 (measured fp16/loader noise reaches 0.0013). Test scans accessed: 0.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src  # noqa: E402,F401
from experiments import evaluate_b16_b9star_b14_ensemble as b16  # noqa: E402
from experiments.train_b21_vit_specialist import base_run, base_selection, config as spec_config, selection_label  # noqa: E402
from src.proposed.b21_vit3d import ViTSeg3D  # noqa: E402
from src.proposed.cnn_members import cnn_probabilities, integrity, load_b14, load_b9star  # noqa: E402
from src.proposed.vit_seg_training import SPLIT_SHA, case_dice, validation_loader, vit_probabilities  # noqa: E402

REGIONS = ("ET", "TC", "WT")
THRESHOLD = 0.5
ADOPTION = {"ET": 0.8993, "TC": 0.9216, "WT": 0.9218}  # ET strictly greater, TC/WT at least
B16_ET = 0.8992948532104492
RECORDED = {("B9*", "ET"): b16.B9M["ET"], ("B9*", "TC"): b16.B9M["TC"], ("B9*", "WT"): b16.B9M["WT"],
            ("B14", "ET"): b16.B14M["ET"], ("B16 (champion)", "ET"): B16_ET}
REPRODUCTION_TOLERANCE = 1e-4  # cached volumes reproduce the recorded scores to ~3e-6
# Per-scan check against each member's recorded per-case CSV, applied as each scan completes. Measured noise
# against the B16 run's CSV (original loader, fp16) reaches 0.00127 (B9* ET, BraTS-GLI-01347-000); 1e-3 would
# abort a correct run, so 2e-3. Any axis swap or flip moves a scan's Dice by far more.
PER_SCAN_TOLERANCE = 2e-3
B9_REFERENCE = ROOT / "results/proposed_method/b9star_reference/per_case_metrics.csv"
PRIMARY = "B22 (primary)"
# region -> row name -> {member: weight}; members b9 (its channel for the region), b14 (ET), vit (specialist)
ROWS = {
    "ET": {"B9*": {"b9": 1.0}, "B14": {"b14": 1.0}, "B16 (champion)": {"b9": .5, "b14": .5},
           "ViT-ET specialist": {"vit": 1.0}, PRIMARY: {"b9": 1 / 3, "b14": 1 / 3, "vit": 1 / 3},
           "Secondary: B9* + ViT-ET (1/2 each)": {"b9": .5, "vit": .5},
           "Secondary: B16 + ViT-ET (1/2 each)": {"b9": .25, "b14": .25, "vit": .5}},
    "TC": {"B9*": {"b9": 1.0}, "ViT-TC specialist": {"vit": 1.0}, PRIMARY: {"b9": .5, "vit": .5}},
    "WT": {"B9*": {"b9": 1.0}, "ViT-WT specialist": {"vit": 1.0}, PRIMARY: {"b9": .5, "vit": .5}},
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, default=float) + "\n")


def load_specialist(region: str, base: str) -> tuple[torch.nn.Module, dict]:
    cfg = spec_config(region, base)
    checkpoint = ROOT / "checkpoints/proposed_method" / cfg.run / "best.pth"
    summary = json.loads((ROOT / "results/proposed_method" / cfg.run / "summary.json").read_text())
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = ViTSeg3D(out_channels=1); model.load_state_dict(payload["model"], strict=True)
    model = model.cuda().eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, {"run": cfg.run, "checkpoint": str(checkpoint), "sha256": sha256(checkpoint),
                   "best_epoch": payload["epoch"], "region_dice": summary[region], "gpu_hours": summary["gpu_hours"]}


def check_probability(name: str, p: torch.Tensor):
    if not torch.isfinite(p).all() or bool((p < 0).any()) or bool((p > 1).any()):
        raise RuntimeError(f"{name}: probability map non-finite or outside [0, 1]")


def compare(rows: list[dict], a: str, b: str) -> dict:
    return {"wins": sum(r[a] > r[b] + 1e-12 for r in rows), "ties": sum(abs(r[a] - r[b]) <= 1e-12 for r in rows),
            "losses": sum(r[a] < r[b] - 1e-12 for r in rows), "cases": len(rows)}


def recorded_per_case(base: str) -> dict[tuple[str, str], dict[str, float]]:
    """(row name, region) -> {case: recorded Dice}, from each member's own recorded per-case CSV."""
    read = lambda path: list(csv.DictReader(path.open()))
    b16_rows, b9_rows = read(b16.RESULT / "per_case_metrics.csv"), read(B9_REFERENCE)
    out = {("B9*", "ET"): {r["case_ID"]: float(r["B9star_Dice"]) for r in b16_rows},
           ("B14", "ET"): {r["case_ID"]: float(r["B14_Dice"]) for r in b16_rows},
           ("B16 (champion)", "ET"): {r["case_ID"]: float(r["B16_Dice"]) for r in b16_rows}}
    for region in ("TC", "WT"):  # the B16 run records ET only; B9* TC/WT come from the B9* reference
        out[("B9*", region)] = {r["case_ID"]: float(r[f"{region}_Dice"]) for r in b9_rows}
    for region in REGIONS:
        path = ROOT / "results/proposed_method" / spec_config(region, base).run / "per_case_metrics.csv"
        out[(f"ViT-{region} specialist", region)] = {r["case_ID"]: float(r[f"{region}_Dice"]) for r in read(path)}
    return out


def check_scan(case: str, row: dict, recorded: dict, worst: dict):
    """Abort on the first member whose Dice on this scan differs from its recorded value by more than the tolerance."""
    for (name, region), values in recorded.items():
        value, reference = row[f"{region} | {name}"], values[case]
        if np.isnan(value) and np.isnan(reference):
            continue
        difference = abs(value - reference) if np.isfinite(value) and np.isfinite(reference) else float("inf")
        key = f"{name} {region}"
        if difference > worst[key][0]:
            worst[key] = (difference, case)
        if difference > PER_SCAN_TOLERANCE:
            raise RuntimeError(f"{case}: {key} Dice {value:.6f} vs recorded {reference:.6f} (|diff| {difference:.6f} > "
                               f"{PER_SCAN_TOLERANCE}); members are not in the recorded space — aborting")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", choices=("nomae", "mae"), required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--relabel", action="store_true",
                   help="CPU only: refresh the selection status and adoption verdict of a finished run (no recomputation)")
    a = p.parse_args()
    selection, label = base_selection(), selection_label(a.base)
    out = ROOT / "results/proposed_method/b22_vit_cnn_fusion" / f"run_001_{a.base}"
    if a.relabel:
        s = json.loads((out / "summary.json").read_text())
        s.update(selection_status=label, base_selection=selection, adopted=s["rule_met"] and label == "selected")
        write_json(out / "summary.json", s)
        (out / "report.md").write_text(report(s, json.loads((out / "provenance.json").read_text())["vit_specialists"]))
        print(f"B22 {a.base}: selection={label} rule_met={s['rule_met']} adopted={s['adopted']}")
        return
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "console.log").open("a")

    def emit(message: str):
        line = f"[{datetime.now():%H:%M:%S}] {message}"; print(line, flush=True); log.write(line + "\n"); log.flush()

    write_json(out / "config.json", {
        "experiment": "B22 — fixed-weight fusion of B9*, B14 and the B21 ViT specialists", "training": False,
        "base": a.base, "selection_status_at_run": label, "base_selection": selection,
        "rows": {r: {n: {m: w for m, w in spec.items()} for n, spec in rows.items()} for r, rows in ROWS.items()},
        "primary_row": PRIMARY, "threshold": THRESHOLD, "average_probabilities": True, "weight_search": False,
        "threshold_search": False, "TTA": False, "postprocessing": False, "adoption_rule": ADOPTION,
        "CNN_inference": "official inference(): fp16 autocast, roi 240x240x160 (as B16)",
        "ViT_inference": "sliding window 128^3, overlap 0.5, gaussian, bf16", "validation_scans": 204,
        "test_scans_accessed": 0, "split_sha256": SPLIT_SHA})
    emit(f"B22 base={a.base} selection={label} weights fixed; test_access=0")

    before = integrity()
    b9, b14 = load_b9star(), load_b14()
    vits, vit_info = {}, {}
    for region in REGIONS:
        vits[region], vit_info[region] = load_specialist(region, a.base)
    params = {"B9*": sum(x.numel() for x in b9.parameters()), "B14": sum(x.numel() for x in b14.parameters()),
              **{f"ViT-{r}": sum(x.numel() for x in m.parameters()) for r, m in vits.items()}}
    weights_gib = torch.cuda.memory_allocated() / 2**30
    cats = b16.category_map()
    recorded = recorded_per_case(a.base)
    worst = {f"{name} {region}": (0.0, None) for name, region in recorded}
    acc = {(region, name): b16.initialize_accumulator() for region, rows in ROWS.items() for name in rows}
    per_case, times, peaks = [], {"B16": [], "ViT": []}, {"B16": 0, "ViT": 0}

    with torch.inference_mode():
        for index, (case, image, label_map) in enumerate(validation_loader(a.workers)):
            batch = image[None].cuda(); truth = label_map.bool()
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.perf_counter()
            p9 = cnn_probabilities(b9, batch); p14 = cnn_probabilities(b14, batch)[0]
            torch.cuda.synchronize(); t1 = time.perf_counter(); peaks["B16"] = max(peaks["B16"], torch.cuda.max_memory_allocated())
            torch.cuda.reset_peak_memory_stats()
            pv = {r: vit_probabilities(m, image)[0] for r, m in vits.items()}
            torch.cuda.synchronize(); t2 = time.perf_counter(); peaks["ViT"] = max(peaks["ViT"], torch.cuda.max_memory_allocated())
            if index >= 2:  # exclude warm-up
                times["B16"].append(t1 - t0); times["ViT"].append(t2 - t1)
            shapes = {tuple(p9.shape[1:]), tuple(p14.shape), *(tuple(v.shape) for v in pv.values()), tuple(truth.shape[1:]),
                      tuple(image.shape[1:])}
            if len(shapes) != 1:
                raise RuntimeError(f"{case}: member maps are not in one voxel space: {shapes}")
            for name, tensor in (("B9*", p9), ("B14", p14), *((f"ViT-{r}", v) for r, v in pv.items())):
                check_probability(f"{case} {name}", tensor)
            row = {"case_ID": case, "ET_volume": int(truth[0].sum()), "ET_size_stratum": cats[case]}
            for i, region in enumerate(REGIONS):
                members = {"b9": p9[i], "b14": p14, "vit": pv[region]}
                for name, spec in ROWS[region].items():
                    mask = sum(w * members[m] for m, w in spec.items()) >= THRESHOLD
                    b16.update_accumulator(acc[(region, name)], mask, truth[i], cats[case])
                    row[f"{region} | {name}"] = case_dice(mask, truth[i].cuda())
                    if region == "ET" and name in ("B16 (champion)", PRIMARY):
                        stats = b16.stats(mask, truth[i])
                        for key in ("precision", "recall", "FP", "FN"):
                            row[f"ET | {name} | {key}"] = stats[key]
            check_scan(case, row, recorded, worst)
            per_case.append(row)
            if (index + 1) % 25 == 0:
                emit(f"{index + 1}/204 scans")

    after = integrity()
    if after != before:
        raise RuntimeError("CNN checkpoint hashes changed during B22")
    results = {region: {name: b16.finish_accumulator(acc[(region, name)]) for name in rows} for region, rows in ROWS.items()}
    reproduction = {f"{n} {r}": {"recomputed": results[r][n]["ET"], "recorded": v, "abs_error": abs(results[r][n]["ET"] - v)}
                    for (n, r), v in RECORDED.items()}
    for region in REGIONS:  # each specialist alone must reproduce its own recorded score: proves it shares the labels' space
        value, recorded = results[region][f"ViT-{region} specialist"]["ET"], vit_info[region]["region_dice"]
        reproduction[f"ViT-{region} specialist {region}"] = {"recomputed": value, "recorded": recorded, "abs_error": abs(value - recorded)}
    if any(x["abs_error"] > REPRODUCTION_TOLERANCE for x in reproduction.values()):
        raise RuntimeError(f"reproduction of recorded member scores failed (tolerance {REPRODUCTION_TOLERANCE}): {reproduction}")

    dice = lambda region, name: results[region][name]["ET"]  # finish_accumulator names the Dice 'ET'
    table = {"B9*": {r: dice(r, "B9*") for r in REGIONS}, "B14": {"ET": dice("ET", "B14"), "TC": dice("TC", "B9*"), "WT": dice("WT", "B9*")},
             "B16 (champion)": {"ET": dice("ET", "B16 (champion)"), "TC": dice("TC", "B9*"), "WT": dice("WT", "B9*")},
             "ViT specialists (alone)": {r: dice(r, f"ViT-{r} specialist") for r in REGIONS},
             PRIMARY: {r: dice(r, PRIMARY) for r in REGIONS}}
    for name in list(ROWS["ET"])[-2:]:
        table[name] = {"ET": dice("ET", name), "TC": dice("TC", PRIMARY), "WT": dice("WT", PRIMARY)}
    for scores in table.values():
        scores["Mean"] = float(np.mean([scores[r] for r in REGIONS]))
    b22 = table[PRIMARY]
    meets = {"ET": b22["ET"] > ADOPTION["ET"], "TC": b22["TC"] >= ADOPTION["TC"], "WT": b22["WT"] >= ADOPTION["WT"]}
    rule_met = all(meets.values())
    adopted = rule_met and label == "selected"

    # per-case diagnostics (ET)
    et = lambda n: f"ET | {n}"
    finite = [r for r in per_case if all(np.isfinite(r[et(n)]) for n in ROWS["ET"])]
    nonempty = [r for r in finite if r["ET_volume"] > 0]
    hardest = sorted(finite, key=lambda r: r[et("B9*")])[:51]
    small = [r for r in finite if r["ET_size_stratum"] == "small"]
    diagnostics = {
        "B22_vs_B16": {"all": compare(finite, et(PRIMARY), et("B16 (champion)")),
                       "small_ET": compare(small, et(PRIMARY), et("B16 (champion)")),
                       "hardest_quartile": compare(hardest, et(PRIMARY), et("B16 (champion)"))},
        "hardest_quartile_cases": len(hardest),
        "hardest_quartile_ET": {n: float(np.mean([r[et(n)] for r in hardest])) for n in ROWS["ET"]},
        "oracle_B16_or_B22": float(np.mean([max(r[et("B16 (champion)")], r[et(PRIMARY)]) for r in nonempty])),
        "oracle_B9star_B14_ViT": float(np.mean([max(r[et("B9*")], r[et("B14")], r[et("ViT-ET specialist")]) for r in nonempty])),
        "oracle_cases": len(nonempty), "oracle_diagnostic_only": True}
    for region in ("TC", "WT"):
        rows = [r for r in per_case if np.isfinite(r[f"{region} | {PRIMARY}"]) and np.isfinite(r[f"{region} | B9*"])]
        diagnostics[f"{region}_B22_vs_B9star"] = compare(rows, f"{region} | {PRIMARY}", f"{region} | B9*")

    gpu_hours = {"ViT base": json.loads((base_run(a.base) / "summary.json").read_text())["gpu_hours"],
                 **{f"ViT-{r} specialist": vit_info[r]["gpu_hours"] for r in REGIONS}}
    if a.base == "mae":
        gpu_hours["MAE pretraining"] = json.loads((ROOT / "results/proposed_method/b21_mae/run_001/summary.json").read_text())["gpu_hours"]
    efficiency = {
        "parameters": {"B16": params["B9*"] + params["B14"], "B22": sum(params.values()), "members": params},
        "seconds_per_scan": {"B16": float(np.mean(times["B16"])), "ViT specialists": float(np.mean(times["ViT"])),
                             "B22": float(np.mean(times["B16"]) + np.mean(times["ViT"]))},
        "peak_inference_GiB": {"B16": peaks["B16"] / 2**30, "B22": max(peaks.values()) / 2**30,
                               "resident_weights_all_members": weights_gib},
        "new_training_gpu_hours": {**gpu_hours, "total": sum(gpu_hours.values())}}

    with (out / "per_case_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_case[0])); writer.writeheader(); writer.writerows(per_case)
    write_json(out / "provenance.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(), "host": socket.gethostname(), "platform": platform.platform(),
        "python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
        "B9star": before[0], "B14": before[1], "cnn_hashes_unchanged": True, "vit_specialists": vit_info,
        "split_sha256": SPLIT_SHA, "test_scans_accessed": 0})
    summary = {"status": "completed", "selection_status": label, "base": a.base, "base_selection": selection,
               "table": table, "adoption_rule": ADOPTION, "rule_checks": meets, "rule_met": rule_met, "adopted": adopted,
               "et_diagnostics": {n: results["ET"][n] for n in ROWS["ET"]},
               "tc_wt_diagnostics": {r: results[r] for r in ("TC", "WT")}, "diagnostics": diagnostics,
               "reproduction": reproduction,
               "per_scan_check": {"tolerance": PER_SCAN_TOLERANCE, "scans_checked": len(per_case),
                                  "worst": {k: {"abs_diff": d, "case": c} for k, (d, c) in worst.items()}},
               "efficiency": efficiency, "cnn_hashes_unchanged": True,
               "validation_scans": len(per_case), "test_scans_accessed": 0}
    write_json(out / "summary.json", summary)
    (out / "report.md").write_text(report(summary, vit_info))
    emit(f"B22 [{label}] ET={b22['ET']:.4f} TC={b22['TC']:.4f} WT={b22['WT']:.4f} Mean={b22['Mean']:.4f} "
         f"rule_met={rule_met} adopted={adopted}")


def report(s: dict, vit_info: dict) -> str:
    label, t, d, e = s["selection_status"], s["table"], s["diagnostics"], s["efficiency"]
    status = {"provisional": "**PROVISIONAL.** The ViT specialists come from the no-MAE base, and the base-selection rule is still "
                             "pending (the MAE base has not finished). This result cannot be adopted until the rule is decided.",
              "selected": f"The {s['base']} base won the base-selection rule; this is the B22 result of record.",
              "not selected": "**Not the B22 of record:** the base-selection rule chose the other base. Shown for comparison only."}[label]
    if s["rule_met"]:
        verdict = ("**B22 is adopted as the new champion.**" if s["adopted"] else
                   "The adoption rule's numbers are met, but B22 is not adopted while its base is not the selected one.")
    else:
        failed = ", ".join(r for r, ok in s["rule_checks"].items() if not ok)
        verdict = f"**The adoption rule is not met ({failed}); B16 stays champion.**"
    lines = [f"# B22 — fixed-weight ViT + CNN fusion ({s['base']} base)", "", status, "",
             "ET = 1/3 B9* + 1/3 B14 + 1/3 ViT-ET; TC = 1/2 B9* + 1/2 ViT-TC; WT = 1/2 B9* + 1/2 ViT-WT; probabilities averaged, "
             "threshold 0.5; nothing tuned. Validation, 204 scans; Dice averaged over scans with a non-empty reference. Test scans accessed: 0.", "",
             "| Model | ET | TC | WT | Mean |", "|---|---:|---:|---:|---:|"]
    for name, row in t.items():
        bold = "**" if name == PRIMARY else ""
        lines.append(f"| {bold}{name}{bold} | {row['ET']:.4f} | {row['TC']:.4f} | {row['WT']:.4f} | {row['Mean']:.4f} |")
    lines += ["", "Secondary rows change ET only (TC, WT as in the primary row); they were fixed in advance and are not used to pick a winner.", "",
              f"Adoption rule: ET > {ADOPTION['ET']} and TC ≥ {ADOPTION['TC']} and WT ≥ {ADOPTION['WT']}. "
              + ", ".join(f"{r} {'met' if ok else 'not met'}" for r, ok in s["rule_checks"].items()) + f". {verdict}", "",
              "## ET diagnostics", "",
              "| Model | ET | Precision | Recall | FP voxels | FN voxels | Small | Medium | Large | Surface Dice @2 mm | HD95 (mm) | Hardest 25% |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, m in s["et_diagnostics"].items():
        lines.append(f"| {name} | {m['ET']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['FP']:,} | {m['FN']:,} | {m['small_ET']:.4f} | "
                     f"{m['medium_ET']:.4f} | {m['large_ET']:.4f} | {m['SurfaceDice2mm']:.4f} | {m['HD95']:.2f} | {d['hardest_quartile_ET'][name]:.4f} |")
    w = d["B22_vs_B16"]
    lines += ["", f"Hardest 25% = the {d['hardest_quartile_cases']} scans with the lowest B9* ET Dice. HD95 averaged over finite cases.", "",
              "Per-scan ET, B22 vs B16 (wins / ties / losses): "
              + "; ".join(f"{k.replace('_', ' ')} {v['wins']} / {v['ties']} / {v['losses']}" for k, v in w.items()) + ".", "",
              f"Oracle selectors (diagnostic only, not deployable), ET over {d['oracle_cases']} non-empty scans: best of B16 or B22 per scan "
              f"{d['oracle_B16_or_B22']:.4f}; best of B9*, B14 or ViT-ET per scan {d['oracle_B9star_B14_ViT']:.4f}.", "",
              "## TC and WT diagnostics", "", "| Region | Model | Dice | Precision | Recall | Surface Dice @2 mm | HD95 (mm) |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for region, rows in s["tc_wt_diagnostics"].items():
        for name, m in rows.items():
            lines.append(f"| {region} | {name} | {m['ET']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['SurfaceDice2mm']:.4f} | {m['HD95']:.2f} |")
    lines += ["", "Per-scan B22 vs B9* (wins / ties / losses): " + "; ".join(
        f"{r} {d[f'{r}_B22_vs_B9star']['wins']} / {d[f'{r}_B22_vs_B9star']['ties']} / {d[f'{r}_B22_vs_B9star']['losses']}" for r in ("TC", "WT")) + ".",
        "", "## Efficiency (1 × H100)", "", "| | B16 | B22 |", "|---|---:|---:|",
        f"| Parameters | {e['parameters']['B16'] / 1e6:.2f} M | {e['parameters']['B22'] / 1e6:.2f} M |",
        f"| Inference time per scan | {e['seconds_per_scan']['B16']:.2f} s | {e['seconds_per_scan']['B22']:.2f} s |",
        f"| Peak inference memory | {e['peak_inference_GiB']['B16']:.1f} GiB | {e['peak_inference_GiB']['B22']:.1f} GiB |",
        f"| New training compute | 0 (reuses B9*, B14) | {e['new_training_gpu_hours']['total']:.2f} GPU-h |", "",
        "B22 training compute: " + ", ".join(f"{k} {v:.2f} h" for k, v in e["new_training_gpu_hours"].items() if k != "total") + ". "
        f"Peak memory is measured with all five members' weights resident ({e['peak_inference_GiB']['resident_weights_all_members']:.2f} GiB), "
        "so the B16 figure is slightly overstated. Times exclude the first two (warm-up) scans.", "",
        "## Provenance", "",
        f"CNN checkpoints unchanged (SHA-256 checked before and after): B9* `{b16.B9_SHA[:12]}…`, B14 `{b16.B14_SHA[:12]}…`. "
        "ViT specialists: " + "; ".join(f"{r} `{v['sha256'][:12]}…` (epoch {v['best_epoch']})" for r, v in vit_info.items()) + ".", "",
        f"Every member alone reproduces its recorded score within {REPRODUCTION_TOLERANCE:g} (otherwise the run aborts), so all members "
        "share the labels' voxel space: " + "; ".join(f"{k} {v['recomputed']:.6f} vs {v['recorded']:.6f}" for k, v in s["reproduction"].items()) + ".", "",
        f"Per-scan check (abort on the first scan off by more than {s['per_scan_check']['tolerance']:g} from the member's recorded per-case CSV), "
        f"{s['per_scan_check']['scans_checked']} scans passed. Largest per-scan difference: "
        + "; ".join(f"{k} {v['abs_diff']:.5f}" + (f" ({v['case']})" if v["case"] else "") for k, v in s["per_scan_check"]["worst"].items()) + "."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
