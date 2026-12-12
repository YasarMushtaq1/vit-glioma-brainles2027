"""B25/B1 rows R8 and R9 on validation (bratsmetrics env, CPU). Validation only.

  micromamba run -n bratsmetrics python b25/b1_resencl_rows.py r8 [--workers 32]   # before b1_features.py --base resencl
  micromamba run -n bratsmetrics python b25/b1_resencl_rows.py r9 [--workers 32]   # after b1_verifier.py --base resencl

R8 = the ResEnc L masks (results/b25_b1/resencl_val, nnU-Net's region decoding). R9 = R8 with the components listed in
results/b25_b1/val_resencl/patient/decisions.json ("R9") removed; 26-connected components recomputed exactly as in
b1_features.py / b1_rows.py; every listed id is checked to exist. Truth = the B25 cache truth (as for R0-R7). Writes
results/b25_b1/val/rows/R8_resencl/ and R9_resencl_b1/ masks/<case>.npz (truth__/pred__ packed, the B24 format), so
b1_score.py and baselines/b24_lesionwise.py score them like every other row.
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import cc3d
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b25_analyze import unpack  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "results/b25_diagnosis/cache"
RESENCL = ROOT / "results/b25_b1/resencl_val"
VAL = ROOT / "results/b25_b1/val"
REGIONS = ("ET", "TC", "WT")
STAGE, DECISIONS = "r8", {}


def packed(prefix: str, masks: np.ndarray) -> dict:
    return {f"{prefix}__shape": np.array(masks.shape), f"{prefix}__bits": np.packbits(masks.astype(bool).ravel())}


def build(case: str) -> str:
    truth, base = unpack(np.load(CACHE / f"{case}.npz"), "truth"), unpack(np.load(RESENCL / f"{case}.npz"), "mask")
    if base.shape != truth.shape:
        raise RuntimeError(f"{case}: ResEnc L masks {base.shape} vs truth {truth.shape}")
    if STAGE == "r8":
        name, out = "R8_resencl", base
    else:
        name, out = "R9_resencl_b1", base.copy()
        for i, region in enumerate(REGIONS):
            ids = DECISIONS[case][region]
            if ids:
                cc = cc3d.connected_components(base[i].astype(np.uint8), connectivity=26)
                if max(ids) > int(cc.max()):
                    raise RuntimeError(f"{case} {region}: component id out of range")
                out[i] &= ~np.isin(cc, ids)
    folder = VAL / "rows" / name / "masks"; folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / f"{case}.npz", **packed("truth", truth), **packed("pred", out))
    return case


def main():
    global STAGE, DECISIONS
    parser = argparse.ArgumentParser(); parser.add_argument("stage", choices=("r8", "r9"))
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    STAGE = args.stage
    ids = sorted((ROOT / "baselines/splits/val_ids.txt").read_text().split())
    if STAGE == "r9":
        DECISIONS = json.loads((ROOT / "results/b25_b1/val_resencl/patient/decisions.json").read_text())["R9"]
    with get_context("fork").Pool(args.workers) as pool:  # fork: workers inherit STAGE and DECISIONS
        done = pool.map(build, ids, chunksize=1)
    print(f"{STAGE}: rows built for {len(done)} scans", flush=True)


if __name__ == "__main__":
    main()
