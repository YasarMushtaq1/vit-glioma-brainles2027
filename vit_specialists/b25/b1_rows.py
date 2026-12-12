"""B25/B1 §6 rows R0-R7 on validation (bratsmetrics env, CPU): build each row's region masks. Validation only.

  micromamba run -n bratsmetrics python b25/b1_rows.py [--workers 32]

R0 = nnU-Net primary masks (B25 cache, as scored in B24). R3 = nnU-Net's region decoding of the 5-fold mean map
(ET = p_ET > 0.5; TC = p_TC > 0.5 or ET; WT = p_WT > 0.5 or TC). R1, R2, R4-R7 = R0 with the components listed in
results/b25_b1/val/<scheme>/decisions.json removed (26-connected components recomputed exactly as in b1_features.py;
every listed id is checked to exist). Primary scheme = patient (addendum 03); R4-R7 are also built for the pre-declared
scan_mod5 scheme (suffix _scanmod5, sensitivity). Masks are per region and not re-nested (internal scoring).
Writes results/b25_b1/val/rows/<row>/masks/<case>.npz (truth__/pred__ packed, the B24 format).
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cc3d
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b25_analyze import unpack  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "results/b25_diagnosis/cache"
FOLDS = ROOT / "results/b25_b1/folds_val"
VAL = ROOT / "results/b25_b1/val"
REGIONS = ("ET", "TC", "WT")
NAMES = {"R1": "R1_size_thresholds", "R2": "R2_fold_uncertainty", "R4": "R4_cross_arch", "R5": "R5_within_arch",
         "R6": "R6_vit_only", "R7": "R7_fixed_threshold"}
_DECISIONS = {}


def packed(prefix: str, masks: np.ndarray) -> dict:
    return {f"{prefix}__shape": np.array(masks.shape), f"{prefix}__bits": np.packbits(masks.astype(bool).ravel())}


def build(case: str):
    entry, folds = np.load(CACHE / f"{case}.npz"), np.load(FOLDS / f"{case}.npz")
    truth, base = unpack(entry, "truth"), unpack(entry, "nnunet")
    mean = folds["mean"].astype(np.float32)
    et = mean[0] > 0.5; tc = (mean[1] > 0.5) | et; wt = (mean[2] > 0.5) | tc
    rows = {"R0_nnunet_primary": base, "R3_fold_ensemble": np.stack([et, tc, wt])}
    ccs = [cc3d.connected_components(base[i].astype(np.uint8), connectivity=26) for i in range(3)]
    for scheme, decisions in _DECISIONS.items():
        for key, removed in decisions.items():
            out = base.copy()
            for i, region in enumerate(REGIONS):
                ids = removed[case][region]
                if ids:
                    if max(ids) > int(ccs[i].max()):
                        raise RuntimeError(f"{case} {region}: component id out of range")
                    out[i] &= ~np.isin(ccs[i], ids)
            rows[NAMES[key] + ("" if scheme == "patient" else "_scanmod5")] = out
    t = packed("truth", truth)
    for name, masks in rows.items():
        folder = VAL / "rows" / name / "masks"; folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / f"{case}.npz", **t, **packed("pred", masks))
    return case


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    ids = sorted((ROOT / "baselines/splits/val_ids.txt").read_text().split())
    for scheme in ("patient", "scan_mod5"):
        d = json.loads((VAL / scheme / "decisions.json").read_text())
        _DECISIONS[scheme] = d if scheme == "patient" else {k: d[k] for k in ("R4", "R5", "R6", "R7")}
    with Pool(args.workers) as pool:
        done = pool.map(build, ids, chunksize=1)
    print(f"rows built for {len(done)} scans: {sorted(p.name for p in (VAL / 'rows').iterdir())}", flush=True)


if __name__ == "__main__":
    main()
