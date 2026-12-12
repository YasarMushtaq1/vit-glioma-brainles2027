"""ONE-SHOT, PRE-DECLARED test evaluation: B16 and B22 on the 255 held-out GLI test scans,
plus the B21 no-MAE ViT base alone as a secondary row. Authorised once by the project owner.

  python experiments/evaluate_b22_test.py

Declared before any test scan is read (written to config.json, with the SHA-256 of every checkpoint and
of this script):
  B16 (primary comparison): ET = 1/2 B9* + 1/2 B14;            TC = B9*;                 WT = B9*
  B22 (primary):            ET = 1/3 B9* + 1/3 B14 + 1/3 ViT-ET; TC = 1/2 B9* + 1/2 ViT-TC; WT = 1/2 B9* + 1/2 ViT-WT
  Secondary: B21 ViT base (no MAE), 3-channel output alone.
  Threshold 0.5 on (averaged) sigmoid probabilities. Metric: MONAI DiceMetric(include_background=True,
  reduction="mean_batch") per region (scans with an empty reference are ignored, as on validation); Mean =
  mean of ET, TC, WT. Also per-scan B22-vs-B16 wins/ties/losses per region. All three rows are reported
  whatever the outcome; no model, weight or threshold changes after this run.

Safeguards: a lock file makes the run happen once; before the test set, 8 validation scans go through the
exact test pipeline and must match their recorded per-case Dice within 2e-3; checkpoint hashes are checked
before and after; no score is printed until all 255 scans are done. Test volumes are transformed in memory
(the baseline's own transform) and never written to the cache.
"""
from __future__ import annotations

import csv
import hashlib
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
from monai.transforms import NormalizeIntensity
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src  # noqa: E402
from src.data.brats_dataset import load_manifest  # noqa: E402
from src.proposed.b21_cache import labelled_transform  # noqa: E402
from src.proposed.b21_vit3d import ViTSeg3D  # noqa: E402
from src.proposed.cnn_members import cnn_probabilities, integrity, load_b14, load_b9star  # noqa: E402
from src.proposed.vit_seg_training import SPLIT_SHA, case_dice, vit_probabilities  # noqa: E402

REGIONS = ("ET", "TC", "WT")
THRESHOLD = 0.5
CKPT = ROOT / "checkpoints/proposed_method"
VIT = {"ET": CKPT / "b21_vit_spec_et_nomae/run_001/best.pth", "TC": CKPT / "b21_vit_spec_tc_nomae/run_001/best.pth",
       "WT": CKPT / "b21_vit_spec_wt_nomae/run_001/best.pth", "base": CKPT / "b21_vit_base_nomae/run_001/best.pth"}
B22_VAL = ROOT / "results/proposed_method/b22_vit_cnn_fusion/run_001_nomae"
BASE_VAL = ROOT / "results/proposed_method/b21_vit_base_nomae/run_001/per_case_metrics.csv"
OUT = ROOT / "results/proposed_method/b22_test/run_001"
ROWS = ("B16", "B22", "ViT base (no MAE)")
CHECK_SCANS, CHECK_TOLERANCE = 8, 2e-3


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, default=float) + "\n")


def manifest(split: str) -> list[dict]:
    """train/val from the b16 bundle. The bundle ships no test.csv; it was rebuilt as the GLI scans in neither
    train nor val, and is accepted only if its SHA-256 equals the recorded manifest_sha256['test']."""
    meta = json.loads((src.B16_ROOT / "data/splits/split_metadata.json").read_text())
    if meta["split_mapping_sha256"] != SPLIT_SHA or any(meta["patient_overlap"].values()):
        raise RuntimeError("split integrity failure")
    path = (ROOT if split == "test" else src.B16_ROOT) / f"data/splits/{split}.csv"
    if sha256(path) != meta["manifest_sha256"][split]:
        raise RuntimeError(f"{path} does not match the recorded {split} manifest hash")
    return load_manifest(path, project_root=src.B16_ROOT)


class Volumes(Dataset):
    """Baseline transform in memory (= the validation cache before normalisation), then normalisation."""

    def __init__(self, records: list[dict]):
        self.records, self.transform = records, labelled_transform()
        self.normalise = NormalizeIntensity(nonzero=True, channel_wise=True)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        data = self.transform(dict(self.records[index]))
        image = torch.as_tensor(np.asarray(data["image"], dtype=np.float32))
        label = torch.as_tensor(np.asarray(data["label"])).to(torch.uint8)
        return self.records[index]["scan_id"], torch.as_tensor(self.normalise(image)), label


def loader(records: list[dict]) -> DataLoader:
    return DataLoader(Volumes(records), batch_size=1, shuffle=False, num_workers=12, collate_fn=lambda b: b[0])


def load_vit(path: Path, channels: int) -> torch.nn.Module:
    model = ViTSeg3D(out_channels=channels)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"], strict=True)
    model = model.cuda().eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def predict(models: dict, case: str, image: torch.Tensor, truth_shape) -> dict[str, torch.Tensor]:
    """Row -> (3, D, H, W) bool masks (ET, TC, WT)."""
    p9 = cnn_probabilities(models["b9"], image[None].cuda()); p14 = cnn_probabilities(models["b14"], image[None].cuda())[0]
    pv = {r: vit_probabilities(models[r], image)[0] for r in REGIONS}; pb = vit_probabilities(models["base"], image)
    maps = [p9[0], p9[1], p9[2], p14, *pv.values(), *pb]
    if len({tuple(m.shape) for m in maps} | {tuple(truth_shape)}) != 1:
        raise RuntimeError(f"{case}: member maps are not in one voxel space")
    if any(not torch.isfinite(m).all() or bool((m < 0).any()) or bool((m > 1).any()) for m in maps):
        raise RuntimeError(f"{case}: invalid probability map")
    return {"B16": torch.stack([(.5 * p9[0] + .5 * p14) >= THRESHOLD, p9[1] >= THRESHOLD, p9[2] >= THRESHOLD]),
            "B22": torch.stack([((p9[0] + p14 + pv["ET"]) / 3) >= THRESHOLD, (.5 * p9[1] + .5 * pv["TC"]) >= THRESHOLD,
                                (.5 * p9[2] + .5 * pv["WT"]) >= THRESHOLD]),
            "ViT base (no MAE)": pb >= THRESHOLD}


def pipeline_check(models: dict, emit) -> dict:
    """8 validation scans through the exact test pipeline must match their recorded per-case Dice."""
    b22 = {r["case_ID"]: r for r in csv.DictReader((B22_VAL / "per_case_metrics.csv").open())}
    base = {r["case_ID"]: r for r in csv.DictReader(BASE_VAL.open())}
    recorded = lambda case, row, region: float(
        {"B16": b22[case][f"{region} | {'B16 (champion)' if region == 'ET' else 'B9*'}"],
         "B22": b22[case][f"{region} | B22 (primary)"], "ViT base (no MAE)": base[case][f"{region}_Dice"]}[row])
    worst = 0.0
    for case, image, label in loader(manifest("val")[:CHECK_SCANS]):
        truth = label.bool().cuda(); masks = predict(models, case, image, truth.shape[1:])
        for row in ROWS:
            for i, region in enumerate(REGIONS):
                value, reference = case_dice(masks[row][i], truth[i]), recorded(case, row, region)
                if np.isnan(value) and np.isnan(reference):
                    continue
                difference = abs(value - reference)
                worst = max(worst, difference)
                if not difference <= CHECK_TOLERANCE:
                    raise RuntimeError(f"pipeline check failed on {case} {row} {region}: {value} vs {reference}")
    emit(f"pipeline check on {CHECK_SCANS} validation scans: PASS (max |diff| {worst:.5f})")
    return {"validation_scans": CHECK_SCANS, "tolerance": CHECK_TOLERANCE, "max_abs_diff": worst, "status": "PASS"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "attempt.lock").exists():
        raise SystemExit(f"{OUT / 'attempt.lock'} exists: the one-shot test run was already attempted. "
                         "A rerun needs the owner's explicit decision (delete the lock by hand).")
    log = (OUT / "console.log").open("a")

    def emit(message: str):
        line = f"[{datetime.now():%H:%M:%S}] {message}"; print(line, flush=True); log.write(line + "\n"); log.flush()

    before = integrity()
    b22_provenance = json.loads((B22_VAL / "provenance.json").read_text())["vit_specialists"]
    hashes = {k: sha256(p) for k, p in VIT.items()}
    for region in REGIONS:
        if hashes[region] != b22_provenance[region]["sha256"]:
            raise RuntimeError(f"ViT-{region} checkpoint differs from the one B22 was validated with")
    test = manifest("test")
    if len(test) != 255:
        raise RuntimeError(f"expected 255 test scans, found {len(test)}")
    write_json(OUT / "config.json", {
        "experiment": "One-shot pre-declared test evaluation: B16, B22, and the B21 no-MAE ViT base (secondary)",
        "authorised": "once, by the project owner, after B22 was adopted on validation",
        "rows": {"B16": "ET 1/2 B9* + 1/2 B14; TC B9*; WT B9*",
                 "B22": "ET 1/3 B9* + 1/3 B14 + 1/3 ViT-ET; TC 1/2 B9* + 1/2 ViT-TC; WT 1/2 B9* + 1/2 ViT-WT",
                 "ViT base (no MAE)": "secondary: 3-channel B21 base alone"},
        "threshold": THRESHOLD, "metric": "DiceMetric(include_background=True, reduction='mean_batch'); empty references ignored",
        "report_all_rows_whatever_the_outcome": True, "model_changes_after_this_run": False,
        "checkpoints_sha256": {"B9star": before[0], "B14": before[1], **{f"ViT-{k}": v for k, v in hashes.items()}},
        "script_sha256": sha256(Path(__file__)), "split_sha256": SPLIT_SHA, "test_scans": len(test),
        "test_volumes_cached_to_disk": False})

    models = {"b9": load_b9star(), "b14": load_b14(), **{r: load_vit(VIT[r], 1) for r in REGIONS}, "base": load_vit(VIT["base"], 3)}
    with torch.inference_mode():
        check = pipeline_check(models, emit)
        try:  # the one attempt starts here: setup failures above do not consume it
            fd = os.open(OUT / "attempt.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise SystemExit("the one-shot test run was already attempted")
        os.write(fd, datetime.now(timezone.utc).isoformat().encode()); os.close(fd)
        emit(f"test evaluation: {len(test)} scans (no scores shown until the end)")
        metrics = {row: DiceMetric(include_background=True, reduction="mean_batch") for row in ROWS}
        per_case = []
        for index, (case, image, label) in enumerate(loader(test)):
            truth = label.bool().cuda(); masks = predict(models, case, image, truth.shape[1:])
            row = {"case_ID": case, **{f"{r}_volume": int(truth[i].sum()) for i, r in enumerate(REGIONS)}}
            for name in ROWS:
                metrics[name](y_pred=masks[name][None], y=truth[None])
                for i, region in enumerate(REGIONS):
                    row[f"{region} | {name}"] = case_dice(masks[name][i], truth[i])
            per_case.append(row)
            if (index + 1) % 25 == 0:
                emit(f"{index + 1}/{len(test)} scans")
    after = integrity()
    if after != before or any(sha256(p) != hashes[k] for k, p in VIT.items()):
        raise RuntimeError("a checkpoint changed during the test run")

    scores = {}
    for name, metric in metrics.items():
        values = metric.aggregate().cpu().tolist(); scores[name] = dict(zip(REGIONS, values)); scores[name]["Mean"] = float(np.mean(values))
    versus = {}
    for region in REGIONS:
        rows = [r for r in per_case if r[f"{region}_volume"] > 0]
        a, b = (np.array([r[f"{region} | {n}"] for r in rows]) for n in ("B22", "B16"))
        versus[region] = {"B22_wins": int((a > b + 1e-12).sum()), "ties": int((abs(a - b) <= 1e-12).sum()),
                          "B16_wins": int((b > a + 1e-12).sum()), "scans": len(rows)}
    with (OUT / "per_case_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_case[0])); writer.writeheader(); writer.writerows(per_case)
    write_json(OUT / "provenance.json", {"created_utc": datetime.now(timezone.utc).isoformat(), "host": socket.gethostname(),
        "platform": platform.platform(), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
        "checkpoint_hashes_unchanged": True, "pipeline_check": check})
    write_json(OUT / "summary.json", {"status": "completed", "test_scans": len(per_case), "scores": scores,
        "per_scan_B22_vs_B16": versus, "pipeline_check": check, "scans_with_nonempty_reference":
        {r: versus[r]["scans"] for r in REGIONS}})
    delta = {k: (scores["B22"][k] - scores["B16"][k]) * 100 for k in (*REGIONS, "Mean")}
    lines = ["# One-shot test evaluation: B16, B22 and the ViT base", "",
             f"Held-out GLI test split, {len(per_case)} scans, evaluated once with rows, weights and metric declared beforehand "
             "(config.json). No model, weight or threshold changes after this run.", "",
             "| Model | ET | TC | WT | Mean |", "|---|---:|---:|---:|---:|"]
    lines += [f"| {n}{' (secondary)' if n.startswith('ViT') else ''} | {s['ET']:.4f} | {s['TC']:.4f} | {s['WT']:.4f} | {s['Mean']:.4f} |"
              for n, s in scores.items()]
    lines += [f"| B22 − B16 (points) | {delta['ET']:+.2f} | {delta['TC']:+.2f} | {delta['WT']:+.2f} | {delta['Mean']:+.2f} |", "",
              "Scans with a non-empty reference: " + ", ".join(f"{r} {versus[r]['scans']}" for r in REGIONS) + ".", "",
              "Per-scan B22 vs B16 (B22 wins / ties / B16 wins): " + "; ".join(
                  f"{r} {v['B22_wins']} / {v['ties']} / {v['B16_wins']}" for r, v in versus.items()) + ".", "",
              f"Pipeline check: {CHECK_SCANS} validation scans through the identical test pipeline matched their recorded "
              f"per-case Dice (max |diff| {check['max_abs_diff']:.5f}). Checkpoint SHA-256 unchanged before and after."]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    emit("\n".join(lines))


if __name__ == "__main__":
    main()
