"""DIAGNOSTIC ONLY: fixed-weight fusion of B9*, B14 and the B21 stage-2 ViT base model (no MAE).

Not a model-selection step and not B22: the weights below were fixed in the request before any
fused number was seen, nothing is tuned, and the result does not choose any checkpoint.
  ET: B9* + B14 + ViT (1/3 each);  ET: B9* + ViT (0.5/0.5);  TC, WT: B9* + ViT (0.5/0.5); threshold 0.5.
For the ViT's 4 largest per-scan ET losses against B9*, each ground-truth ET voxel the ViT missed
is traced to what the ViT called it (TC-only = non-enhancing core, WT-only = edema, background),
and each extra ET voxel to what the ground truth says it is.
Validation scans only; test access 0; CNN checkpoint hashes checked before and after.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from monai.metrics import DiceMetric

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src  # noqa: E402,F401
from src.proposed.b21_vit3d import ViTSeg3D  # noqa: E402
from src.proposed.cnn_members import cnn_probabilities, integrity, load_b14, load_b9star  # noqa: E402
from src.proposed.vit_seg_training import case_dice, validation_loader, vit_probabilities  # noqa: E402

BASE = ROOT / "results/proposed_method/b21_vit_base_nomae/run_001"
VIT_CKPT = ROOT / "checkpoints/proposed_method/b21_vit_base_nomae/run_001/best.pth"
B9_REF = ROOT / "results/proposed_method/b9star_reference/per_case_metrics.csv"
OUT = BASE / "fusion_diagnostic"
REGIONS = ("ET", "TC", "WT")
# name -> region -> list of (member, weight); members: b9 (3 ch), b14 (ET), vit (3 ch)
MODELS = {
    "B9*": {r: [("b9", 1.0)] for r in REGIONS},
    "B14 (ET) + B9* (TC, WT)": {"ET": [("b14", 1.0)], "TC": [("b9", 1.0)], "WT": [("b9", 1.0)]},
    "ViT base (no MAE)": {r: [("vit", 1.0)] for r in REGIONS},
    "B16 (champion)": {"ET": [("b9", .5), ("b14", .5)], "TC": [("b9", 1.0)], "WT": [("b9", 1.0)]},
    "ET B9*+B14+ViT 1/3; TC, WT B9*+ViT 1/2": {"ET": [("b9", 1 / 3), ("b14", 1 / 3), ("vit", 1 / 3)],
                                              "TC": [("b9", .5), ("vit", .5)], "WT": [("b9", .5), ("vit", .5)]},
    "ET B9*+ViT 1/2; TC, WT B9*+ViT 1/2": {r: [("b9", .5), ("vit", .5)] for r in REGIONS},
}
RECORDED = {"B9*": .895500123500824, "B14 (ET) + B9* (TC, WT)": .8967139720916748, "B16 (champion)": .8992948532104492}


def worst_et_cases(n: int = 4) -> list[str]:
    vit = {r["case_ID"]: r for r in csv.DictReader((BASE / "per_case_metrics.csv").open())}
    b9 = {r["case_ID"]: r for r in csv.DictReader(B9_REF.open())}
    gaps = [(float(vit[c]["ET_Dice"]) - float(b9[c]["ET_Dice"]), c) for c in vit if int(vit[c]["ET_volume"]) > 0]
    return [c for _, c in sorted(gaps)[:n]]


def error_breakdown(vit_masks: torch.Tensor, truth: torch.Tensor) -> dict:
    """vit_masks, truth: (3, D, H, W) bool, channels ET, TC, WT (overlapping regions)."""
    et_p, tc_p, wt_p = vit_masks; et_t, tc_t, wt_t = truth
    missed = et_t & ~et_p; extra = et_p & ~et_t
    return {"gt_ET_voxels": int(et_t.sum()), "vit_ET_voxels": int(et_p.sum()), "TP": int((et_t & et_p).sum()),
            "FN": int(missed.sum()), "FN_called_TC_core": int((missed & tc_p).sum()),
            "FN_called_edema": int((missed & wt_p & ~tc_p).sum()), "FN_called_background": int((missed & ~wt_p).sum()),
            "FP": int(extra.sum()), "FP_on_gt_core_nonET": int((extra & tc_t).sum()),
            "FP_on_gt_edema": int((extra & wt_t & ~tc_t).sum()), "FP_outside_tumour": int((extra & ~wt_t).sum())}


def verdict(e: dict) -> str:
    if e["FP"] > e["FN"]:
        where = max(("necrotic/non-enhancing core", e["FP_on_gt_core_nonET"]), ("edema", e["FP_on_gt_edema"]),
                    ("outside the tumour", e["FP_outside_tumour"]), key=lambda t: t[1])[0]
        return f"over-segmented ET (extra voxels mostly on {where})"
    if e["FN_called_TC_core"] >= max(e["FN_called_edema"], e["FN_called_background"]):
        return "mislabelled ET as TC (called it non-enhancing core)"
    if e["FN_called_background"] >= e["FN_called_edema"]:
        return "missed ET (called it background)"
    return "missed ET (called it edema)"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    before = integrity()
    b9, b14 = load_b9star(), load_b14()
    payload = torch.load(VIT_CKPT, map_location="cpu", weights_only=False)
    vit = ViTSeg3D(3); vit.load_state_dict(payload["model"]); vit = vit.cuda().eval()
    worst = worst_et_cases(); metrics = {m: DiceMetric(include_background=True, reduction="mean_batch") for m in MODELS}
    per_case, breakdown = [], {}
    with torch.no_grad():
        for case, image, label in validation_loader():
            batch = image[None].cuda(); truth = label.bool().cuda()
            probs = {"b9": cnn_probabilities(b9, batch), "b14": cnn_probabilities(b14, batch)[0:1],
                     "vit": vit_probabilities(vit, image)}
            if not (probs["b9"].shape == probs["vit"].shape and probs["b14"].shape[1:] == probs["b9"].shape[1:]):
                raise RuntimeError(f"{case}: member probability maps are not in the same voxel space")
            row = {"case_ID": case, "ET_volume": int(truth[0].sum())}
            for name, spec in MODELS.items():
                masks = []
                for i, region in enumerate(REGIONS):
                    p = sum(w * probs[m][0 if m == "b14" else i] for m, w in spec[region])
                    masks.append(p >= 0.5)
                masks = torch.stack(masks)
                metrics[name](y_pred=masks[None], y=truth[None])
                for i, region in enumerate(REGIONS):
                    row[f"{name} | {region}"] = case_dice(masks[i], truth[i])
                if name == "ViT base (no MAE)" and case in worst:
                    breakdown[case] = error_breakdown(masks, truth)
            per_case.append(row)
    after = integrity()
    if after != before:
        raise RuntimeError("CNN checkpoint hashes changed")
    scores = {}
    for name, metric in metrics.items():
        values = metric.aggregate().cpu().tolist(); scores[name] = dict(zip(REGIONS, values)); scores[name]["Mean"] = float(np.mean(values))
    with (OUT / "per_case_fusion_dice.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_case[0])); writer.writeheader(); writer.writerows(per_case)
    rows = {r["case_ID"]: r for r in per_case}
    for case in worst:
        breakdown[case]["verdict"] = verdict(breakdown[case])
        breakdown[case]["ET_Dice"] = {name: rows[case][f"{name} | ET"] for name in MODELS}
    reproduction = {name: {"recomputed_ET": scores[name]["ET"], "recorded_ET": v, "abs_error": abs(scores[name]["ET"] - v)}
                    for name, v in RECORDED.items()}
    (OUT / "summary.json").write_text(json.dumps({"diagnostic_only": True, "used_for_selection": False,
        "weights_fixed_before_scoring": True, "threshold": 0.5, "vit_checkpoint": str(VIT_CKPT),
        "vit_best_epoch": payload["epoch"], "scores": scores, "reproduction": reproduction,
        "worst_vit_et_cases": breakdown, "cnn_hashes_unchanged": True, "validation_scans": len(per_case),
        "test_scans_accessed": 0}, indent=2) + "\n")
    lines = ["# DIAGNOSTIC ONLY — fixed-weight fusion preview with the no-MAE ViT base", "",
             "Weights fixed in the request before scoring; nothing tuned; not used to select anything. Validation, 204 scans. Test scans accessed: 0.", "",
             "| Model | ET | TC | WT | Mean |", "|---|---:|---:|---:|---:|"]
    lines += [f"| {n} | {s['ET']:.4f} | {s['TC']:.4f} | {s['WT']:.4f} | {s['Mean']:.4f} |" for n, s in scores.items()]
    lines += ["", "Reproduction of recorded ET scores: " + "; ".join(
        f"{n} {v['recomputed_ET']:.6f} vs {v['recorded_ET']:.6f}" for n, v in reproduction.items()) + ".", "",
        "## The ViT's 4 largest ET losses against B9*", "",
        "| Scan | GT ET voxels | ViT ET voxels | Missed → core / edema / background | Extra on core / edema / outside | Verdict |",
        "|---|---:|---:|---|---|---|"]
    for case in worst:
        e = breakdown[case]
        lines.append(f"| {case} | {e['gt_ET_voxels']:,} | {e['vit_ET_voxels']:,} | {e['FN_called_TC_core']:,} / {e['FN_called_edema']:,} / "
                     f"{e['FN_called_background']:,} | {e['FP_on_gt_core_nonET']:,} / {e['FP_on_gt_edema']:,} / {e['FP_outside_tumour']:,} | {e['verdict']} |")
    lines += ["", "| Scan | " + " | ".join(MODELS) + " |", "|---|" + "---:|" * len(MODELS)]
    for case in worst:
        lines.append(f"| {case} | " + " | ".join(f"{breakdown[case]['ET_Dice'][n]:.3f}" for n in MODELS) + " |")
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
