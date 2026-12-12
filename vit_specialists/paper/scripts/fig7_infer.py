"""Fig. 7 data (owner-approved, validation only; b16 env, 1 GPU on the HPC). Writes paper/figures/fig7_data.npz.

  source ~/vit_specialists/env.sh && python paper/scripts/fig7_infer.py

Rule, fixed here before any image is looked at:
  * scans: among validation scans with a non-empty ET reference, those at the 10th, 50th and 90th percentile of the
    recorded B22 (tier (c), seed 3) per-scan ET Dice (results/proposed_method/b23_seed_replicates/validation/
    per_case_metrics.csv); percentile p -> the scan at sorted index round(p/100 * (n - 1)), ascending Dice;
  * slice: the axial slice with the largest ground-truth TC area;
  * shown: FLAIR and T1c slices; contours of ground truth, B9*, ViT base (seed 3), tier (b) (seed 3) and nnU-Net
    primary, each for TC (the region with all four sub-structures inside), threshold 0.5.
Members are run exactly as in B23 (B9*: cnn_probabilities; ViT: vit_probabilities). nnU-Net masks come from the B25
cache (B24 primary row, verified identical to the exported masks). No test scan is read; nothing is written outside
paper/figures.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import src  # noqa: E402,F401
from experiments.evaluate_b23_tiers import load_vit, runs  # noqa: E402
from src.proposed.cnn_members import cnn_probabilities, load_b9star  # noqa: E402
from src.proposed.vit_seg_training import ValidationVolumes, vit_probabilities  # noqa: E402

PER_CASE = ROOT / "results/proposed_method/b23_seed_replicates/validation/per_case_metrics.csv"
CACHE = ROOT / "results/b25_diagnosis/cache"
OUT = ROOT / "paper/figures/fig7_data.npz"
TC = 1  # channel order ET, TC, WT


def unpack(entry, key):
    shape = tuple(int(s) for s in entry[f"{key}__shape"])
    return np.unpackbits(entry[f"{key}__bits"], count=int(np.prod(shape))).reshape(shape).astype(bool)


def main():
    rows = [r for r in csv.DictReader(PER_CASE.open()) if int(r["ET_volume"]) > 0]
    rows.sort(key=lambda r: float(r["seed3 | (c) B22 | ET"]))
    picks = [rows[round(p / 100 * (len(rows) - 1))] for p in (10, 50, 90)]
    cases = [r["case_ID"] for r in picks]
    b9, vit = load_b9star(), load_vit(runs(3)["base"], 3)
    data = ValidationVolumes(cases)
    out = {}
    with torch.inference_mode():
        for k, case in enumerate(cases):
            _, image, label = data[k]
            truth = label.bool().numpy()
            z = int(truth[TC].sum(axis=(0, 1)).argmax())
            p9 = cnn_probabilities(b9, image[None].cuda()).cpu().numpy()
            pv = vit_probabilities(vit, image).cpu().numpy()
            entry = np.load(CACHE / f"{case}.npz")
            masks = {"truth": truth[TC], "B9*": p9[TC] >= 0.5, "ViT": pv[TC] >= 0.5, "tier (b)": (0.5 * p9[TC] + 0.5 * pv[TC]) >= 0.5,
                     "nnU-Net": unpack(entry, "nnunet")[TC]}
            raw = np.load(ROOT / "data/cache/gli_val" / f"{case}.npy")
            out[f"{case}__flair"] = raw[3][:, :, z].astype(np.float32); out[f"{case}__t1c"] = raw[1][:, :, z].astype(np.float32)
            for name, m in masks.items():
                out[f"{case}__{name}"] = m[:, :, z]
            out[f"{case}__meta"] = np.array([z, float(picks[k]["seed3 | (c) B22 | ET"])])
            print(case, "slice", z, "B22 ET Dice", picks[k]["seed3 | (c) B22 | ET"], flush=True)
    out["cases"] = np.array(cases); out["percentiles"] = np.array([10, 50, 90])
    np.savez_compressed(OUT, **out)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
