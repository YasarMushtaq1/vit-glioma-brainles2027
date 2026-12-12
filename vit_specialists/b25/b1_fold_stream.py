"""B25/B1 addendum 02 (b16 env, CPU): stream one fold's validation probability maps into per-scan accumulators.

  python b25/b1_fold_stream.py --fold F --pred DIR      # add fold F, then DIR may be deleted
  python b25/b1_fold_stream.py --finalize               # after all 5 folds: mean, std, fold masks

Each fold's region probabilities (nnU-Net .npz, channels WT, TC, ET, SimpleITK order z, y, x) are moved into our evaluator
space with the same steps as baselines/b24_fusion_val.nnunet_probabilities (checked equal to it on the primary row's
files), reordered ET, TC, WT. Check per scan: nnU-Net's region decoding of the moved probabilities equals the fold's own
exported label map in our space (0 voxels). Accumulated per scan in results/b25_b1/folds_val/<case>.npz: running sum and
sum of squares (float32) and the fold's decoded masks (packed). Finalize keeps only: mean (float16), voxel-wise standard
deviation over the 5 folds (population, float16), and the 5 packed fold masks.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from monai.data import MetaTensor
from monai.transforms import LoadImage, Orientation, Spacing

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baselines.b24_fusion_val import PRIMARY, nnunet_decoded, nnunet_probabilities  # noqa: E402
from baselines.b24_metrics import pack, regions_from_labelmap  # noqa: E402
from baselines.b24_score_val import prediction  # noqa: E402

OUT = ROOT / "results/b25_b1/folds_val"
FOLDS = (0, 1, 2, 3, 4)


def probabilities(folder: Path, case: str) -> torch.Tensor:
    """Same steps as b24_fusion_val.nnunet_probabilities, for any nnU-Net output folder."""
    reference = LoadImage(image_only=True)(str(folder / f"{case}.nii.gz"))
    p = np.load(folder / f"{case}.npz")["probabilities"]
    p = np.ascontiguousarray(p[[2, 1, 0]].transpose(0, 3, 2, 1)).astype(np.float32)
    if p.shape[1:] != tuple(reference.shape):
        raise RuntimeError(f"{case}: probabilities {p.shape} vs label map {tuple(reference.shape)}")
    tensor = MetaTensor(torch.from_numpy(p), affine=reference.affine, meta=dict(reference.meta))
    return torch.as_tensor(Spacing(pixdim=(1.0, 1.0, 1.0), mode="bilinear")(Orientation(axcodes="RAS")(tensor)))


def save(path: Path, record: dict):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **record)
    os.replace(tmp, path)


def add_fold(fold: int, pred: Path, ids: list[str]):
    for case in ids[:3]:  # the generalised loader is the B24 function
        if not torch.equal(probabilities(PRIMARY["nnunet"], case), nnunet_probabilities(case)):
            raise RuntimeError("probability loader differs from b24_fusion_val.nnunet_probabilities")
    OUT.mkdir(parents=True, exist_ok=True)
    for index, case in enumerate(ids):
        path = OUT / f"{case}.npz"
        record = dict(np.load(path)) if path.exists() else {}
        done = [int(f) for f in record.get("folds", [])]
        if fold in done:
            continue
        p = probabilities(pred, case)
        decoded = nnunet_decoded(p)
        exported = prediction(pred / f"{case}.nii.gz", "nnunet")
        if not torch.equal(decoded, exported):
            raise RuntimeError(f"{case}: fold {fold} probabilities do not decode to its exported label map "
                               f"({int((decoded != exported).sum())} voxels)")
        p = p.numpy()
        record["sum"] = record.get("sum", 0) + p
        record["sumsq"] = record.get("sumsq", 0) + p.astype(np.float64) ** 2
        record["sumsq"] = record["sumsq"].astype(np.float32)
        packed = pack(decoded)
        record[f"mask_f{fold}__shape"], record[f"mask_f{fold}__bits"] = packed["shape"], packed["bits"]
        record["folds"] = np.array(sorted(done + [fold]))
        save(path, record)
        if (index + 1) % 25 == 0:
            print(f"fold {fold}: {index + 1}/204", flush=True)


def finalize(ids: list[str]):
    for case in ids:
        path = OUT / f"{case}.npz"
        record = dict(np.load(path))
        if "mean" in record:
            continue
        if [int(f) for f in record["folds"]] != list(FOLDS):
            raise RuntimeError(f"{case}: folds {record['folds']}")
        mean = record["sum"] / len(FOLDS)
        std = np.sqrt(np.maximum(record["sumsq"] / len(FOLDS) - mean ** 2, 0.0))
        out = {"mean": mean.astype(np.float16), "std": std.astype(np.float16), "folds": record["folds"]}
        out.update({k: v for k, v in record.items() if k.startswith("mask_f")})
        save(path, out)
    (OUT.parent / "folds_val_checks.json").write_text(json.dumps({
        "scans": len(ids), "folds": list(FOLDS), "decoding_check": "every fold, every scan: 0 voxels differ",
        "loader_equals_b24_function": True, "kept": "mean, std (float16), 5 packed fold masks", "test_scans_accessed": 0},
        indent=2) + "\n")
    print("finalized", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int); parser.add_argument("--pred"); parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    ids = sorted((ROOT / "baselines/splits/val_ids.txt").read_text().split())
    if len(ids) != 204:
        raise SystemExit("expected 204 validation ids")
    if args.finalize:
        finalize(ids)
    else:
        add_fold(args.fold, Path(args.pred), ids)


if __name__ == "__main__":
    main()
