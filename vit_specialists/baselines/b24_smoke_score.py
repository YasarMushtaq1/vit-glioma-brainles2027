"""B24 Stage 0 smoke scoring (b16 env): map baseline smoke predictions on validation scans into our evaluator space and
score them with the project's Dice (+ HD95). Validation scans only.

  source ~/vit_specialists/env.sh && python baselines/b24_smoke_score.py --pred NAME=DIR [--pred ...] [--nnunet-labels NAME ...]

Checks first that the label branch used for baselines reproduces our evaluator's ground truth exactly (same tensor as
labelled_transform()'s label, which every B21-B23 score used), for each scored scan.
Writes results/baselines/b24_stage0/smoke_scores.json and per-scan masks for the lesion-wise smoke test.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baselines.b24_metrics import REGIONS, pack, regions_from_labelmap, score_case  # noqa: E402
from src.proposed.b21_cache import labelled_transform  # noqa: E402

OUT = ROOT / "results/baselines/b24_stage0"


def nnunet_to_brats(src: Path, dst: Path):
    """nnU-Net region-based output uses ED=1, NCR=2, ET=3 (Dataset137 convention) -> BraTS NCR=1, ED=2, ET=3."""
    image = nib.load(str(src)); labels = np.asarray(image.dataobj)
    brats = np.zeros_like(labels); brats[labels == 1] = 2; brats[labels == 2] = 1; brats[labels == 3] = 3
    nib.save(nib.Nifti1Image(brats.astype(np.uint8), image.affine, image.header), str(dst))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", action="append", default=[], help="NAME=DIR of BraTS-label (or nnU-Net-label) NIfTI")
    parser.add_argument("--nnunet-labels", nargs="*", default=[], help="names whose files use nnU-Net's region labels")
    args = parser.parse_args()
    records = {r["scan_id"]: r for r in json.loads((ROOT / "baselines/splits/trainval_records.json").read_text())}
    val_ids = set((ROOT / "baselines/splits/val_ids.txt").read_text().split())
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "masks").mkdir(exist_ok=True)
    transform, results, masks = labelled_transform(), {}, {}
    for spec in args.pred:
        name, folder = spec.split("=", 1)
        for path in sorted(Path(folder).glob("*.nii.gz")):
            case = path.name[:-7]
            if case not in val_ids:
                raise SystemExit(f"{case} is not a validation scan")
            if case not in masks:
                record = records[case]
                truth = torch.as_tensor(np.asarray(transform({"image": [record[k] for k in ("t1n", "t1c", "t2w", "t2f")],
                                                              "label": record["seg"]})["label"])) > 0.5
                branch = regions_from_labelmap(record["seg"])
                if not torch.equal(truth, branch):
                    raise SystemExit(f"{case}: label branch does not reproduce the evaluator's ground truth")
                masks[case] = {"truth": truth}
                results.setdefault("_identity_check", {})[case] = "label branch == evaluator ground truth (exact)"
            source = path
            if name in args.nnunet_labels:
                source = OUT / f"_tmp_{name}_{case}.nii.gz"; nnunet_to_brats(path, source)
            prediction = regions_from_labelmap(source)
            if source != path:
                source.unlink()
            truth = masks[case]["truth"]
            row = {f"{r}_volume": int(truth[i].sum()) for i, r in enumerate(REGIONS)}
            row.update(score_case(prediction, truth))
            results.setdefault(name, {})[case] = row
            masks[case][name] = prediction
            print(name, case, {k: round(v, 4) for k, v in row.items() if "Dice" in k or "HD95" in k}, flush=True)
    for case, entries in masks.items():
        payload = {}
        for key, value in entries.items():
            packed = pack(value); payload[f"{key}__shape"], payload[f"{key}__bits"] = packed["shape"], packed["bits"]
        np.savez_compressed(OUT / "masks" / f"{case}.npz", **payload)
    (OUT / "smoke_scores.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
