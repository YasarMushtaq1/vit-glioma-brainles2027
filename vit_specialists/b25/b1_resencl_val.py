"""B25/B1 R8 (b16 env, CPU): move the ResEnc L validation probabilities into our evaluator space and keep them per scan.

  python b25/b1_resencl_val.py --pred DIR

For each of the 204 validation scans: region probabilities from DIR (b1_resencl_infer.py) moved with
b1_fold_stream.probabilities (the generalised B24 loader, checked equal to b24_fusion_val.nnunet_probabilities in B1),
reordered ET, TC, WT; nnU-Net's region decoding of them must equal ResEnc L's own exported label map in our space
(0 voxels) or the run aborts. Keeps results/b25_b1/resencl_val/<case>.npz: prob (float16, ET/TC/WT) and the decoded masks
(packed, key "mask"). DIR may then be deleted. Validation only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "b25"))
from b1_fold_stream import probabilities, save  # noqa: E402
from baselines.b24_fusion_val import nnunet_decoded  # noqa: E402
from baselines.b24_metrics import pack  # noqa: E402
from baselines.b24_score_val import prediction  # noqa: E402

OUT = ROOT / "results/b25_b1/resencl_val"


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--pred", required=True)
    args = parser.parse_args()
    pred = Path(args.pred)
    ids = sorted((ROOT / "baselines/splits/val_ids.txt").read_text().split())
    if len(ids) != 204:
        raise SystemExit("expected 204 validation ids")
    OUT.mkdir(parents=True, exist_ok=True)
    for index, case in enumerate(ids):
        p = probabilities(pred, case)
        decoded = nnunet_decoded(p)
        exported = prediction(pred / f"{case}.nii.gz", "nnunet")
        if not torch.equal(decoded, exported):
            raise RuntimeError(f"{case}: ResEnc L probabilities do not decode to its exported label map "
                               f"({int((decoded != exported).sum())} voxels)")
        packed = pack(decoded)
        save(OUT / f"{case}.npz", {"prob": p.numpy().astype(np.float16), "mask__shape": packed["shape"],
                                   "mask__bits": packed["bits"]})
        if (index + 1) % 25 == 0:
            print(f"ResEnc L: {index + 1}/204", flush=True)
    (OUT.parent / "resencl_val_checks.json").write_text(json.dumps({
        "scans": len(ids), "decoding_check": "every scan: 0 voxels differ from ResEnc L's exported label map",
        "kept": "prob (float16, ET/TC/WT), packed decoded masks", "test_scans_accessed": 0}, indent=2) + "\n")
    print("ResEnc L validation maps kept", flush=True)


if __name__ == "__main__":
    main()
