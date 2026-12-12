"""B24 Stage 2: score a folder of baseline label maps on the 204 validation scans with our evaluator (b16 env).

  source ~/vit_specialists/env.sh
  python baselines/b24_score_val.py --pred DIR --row NAME --labels nnunet|brats [--dice-only] [--workers N]
  python baselines/b24_score_val.py --truth-check [--workers N]

Ground truth = the label branch of our transform (baselines/b24_metrics.py), the same tensor every B21-B23 score used.
--truth-check verifies this on all 204 validation scans against labelled_transform()'s label (exact equality) and writes
results/baselines/b24_val/truth_check.json with a hash of the ground-truth masks; every scoring run recomputes that
hash and refuses to score if it differs or the check is missing.
Prediction: nnU-Net labels (ED 1, NCR 2, ET 3) are converted to BraTS labels (NCR 1, ED 2, ET 3) in a temporary NIfTI
with the same header, then go through the same label branch as the ground truth (no post-processing).
Writes results/baselines/b24_val/<row>/per_scan.csv and summary.json (standard Dice; HD95 unless --dice-only), and
masks/<case>.npz (packed truth + prediction) for the official lesion-wise metric unless --dice-only.
Only scans listed in baselines/splits/val_ids.txt are accepted.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import tempfile
from multiprocessing import get_context
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baselines.b24_metrics import REGIONS, aggregate, case_dice, hd95, pack, regions_from_labelmap  # noqa: E402

OUT = ROOT / "results/baselines/b24_val"
VAL_IDS = (ROOT / "baselines/splits/val_ids.txt").read_text().split()
RECORDS = {r["scan_id"]: r for r in json.loads((ROOT / "baselines/splits/trainval_records.json").read_text())}
NNUNET_TO_BRATS = np.array([0, 2, 1, 3], dtype=np.uint8)


def truth(case: str) -> torch.Tensor:
    return regions_from_labelmap(RECORDS[case]["seg"])


def truth_digest(case: str) -> str:
    return hashlib.sha256(pack(truth(case))["bits"].tobytes()).hexdigest()


def _truth_check(case: str) -> tuple[str, bool, str]:
    from src.proposed.b21_cache import labelled_transform
    record = RECORDS[case]
    reference = torch.as_tensor(np.asarray(labelled_transform()({"image": [record[k] for k in ("t1n", "t1c", "t2w", "t2f")],
                                                                  "label": record["seg"]})["label"])) > 0.5
    branch = truth(case)
    return case, bool(torch.equal(reference, branch)), hashlib.sha256(pack(branch)["bits"].tobytes()).hexdigest()


def prediction(path: Path, labels: str) -> torch.Tensor:
    if labels == "brats":
        return regions_from_labelmap(path)
    image = nib.load(str(path)); data = np.asarray(image.dataobj).astype(np.uint8)
    if data.max() > 3:
        raise RuntimeError(f"{path}: unexpected label {data.max()}")
    with tempfile.TemporaryDirectory() as tmp:
        converted = Path(tmp) / path.name
        nib.save(nib.Nifti1Image(NNUNET_TO_BRATS[data], image.affine, image.header), str(converted))
        return regions_from_labelmap(converted)


def _score(job: tuple) -> dict:
    case, folder, labels, dice_only, mask_dir = job
    truth_masks, predicted = truth(case), prediction(Path(folder) / f"{case}.nii.gz", labels)
    if predicted.shape != truth_masks.shape:
        raise RuntimeError(f"{case}: prediction {tuple(predicted.shape)} vs truth {tuple(truth_masks.shape)}")
    row = {"case": case, **{f"{r}_volume": int(truth_masks[i].sum()) for i, r in enumerate(REGIONS)}}
    for i, region in enumerate(REGIONS):
        row[f"{region}_Dice"] = case_dice(predicted[i], truth_masks[i])
        row[f"{region}_HD95"] = float("nan") if dice_only else hd95(predicted[i], truth_masks[i])
    row["truth_sha256"] = hashlib.sha256(pack(truth_masks)["bits"].tobytes()).hexdigest()
    if mask_dir:
        t, p = pack(truth_masks), pack(predicted)
        np.savez_compressed(Path(mask_dir) / f"{case}.npz", truth__shape=t["shape"], truth__bits=t["bits"],
                            pred__shape=p["shape"], pred__bits=p["bits"])
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred"); parser.add_argument("--row"); parser.add_argument("--labels", choices=("nnunet", "brats"))
    parser.add_argument("--dice-only", action="store_true"); parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--truth-check", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    context = get_context("spawn")
    if args.truth_check:
        with context.Pool(args.workers) as pool:
            results = pool.map(_truth_check, VAL_IDS, chunksize=2)
        failed = [c for c, ok, _ in results if not ok]
        record = {"scans": len(results), "all_equal": not failed, "failed": failed,
                  "truth_sha256": {c: h for c, _, h in results}}
        (OUT / "truth_check.json").write_text(json.dumps(record, indent=2) + "\n")
        print(f"truth check: {len(results) - len(failed)}/{len(results)} label-branch == evaluator ground truth")
        sys.exit(1 if failed else 0)
    check = json.loads((OUT / "truth_check.json").read_text())
    if not check["all_equal"] or sorted(check["truth_sha256"]) != sorted(VAL_IDS):
        raise SystemExit("truth check missing or failed; run --truth-check first")
    folder = Path(args.pred)
    found = sorted(p.name[:-7] for p in folder.glob("*.nii.gz"))
    if found != sorted(VAL_IDS):
        raise SystemExit(f"{folder}: expected the {len(VAL_IDS)} validation scans, found {len(found)} files"
                         f"{' incl. non-validation scans' if set(found) - set(VAL_IDS) else ''}")
    out = OUT / args.row; out.mkdir(parents=True, exist_ok=True)
    mask_dir = None if args.dice_only else out / "masks"
    if mask_dir:
        mask_dir.mkdir(exist_ok=True)
    jobs = [(c, str(folder), args.labels, args.dice_only, str(mask_dir) if mask_dir else None) for c in VAL_IDS]
    with context.Pool(args.workers) as pool:
        rows = pool.map(_score, jobs, chunksize=2)
    bad = [r["case"] for r in rows if r["truth_sha256"] != check["truth_sha256"][r["case"]]]
    if bad:
        raise SystemExit(f"ground truth differs from the truth check for {bad[:5]}")
    with open(out / "per_scan.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[k for k in rows[0] if k != "truth_sha256"], extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)
    summary = aggregate(rows)
    if args.dice_only:
        summary = {k: v for k, v in summary.items() if "HD95" not in k}
    summary.update({"row": args.row, "pred": str(folder), "labels": args.labels, "scans": len(rows), "dice_only": args.dice_only})
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in summary.items()}))


if __name__ == "__main__":
    main()
