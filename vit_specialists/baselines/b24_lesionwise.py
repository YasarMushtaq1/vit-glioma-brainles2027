"""B24: official BraTS 2023 lesion-wise Dice / HD95 (bratsmetrics env), run unmodified on in-memory region masks.

  micromamba run -n bratsmetrics python baselines/b24_lesionwise.py --masks DIR --out CSV [--workers N]
  micromamba run -n bratsmetrics python baselines/b24_lesionwise.py --equivalence PRED.nii.gz GT.nii.gz

Official code: rachitsaluja/BraTS-2023-Metrics @ 43c905242b2eecf421d4ab2da7af8ece9777d322 (metrics.py), challenge
"BraTS-GLI" (dilation 3, lesion volume threshold 50 voxels, FP/FN penalised with Dice 0 / HD95 374).

The official entry point get_LesionWiseResults(pred_file, gt_file, ...) reads two label-map NIfTI files and, for each of
WT, TC, ET, isolates that region with get_TissueWiseSeg. Our fused models output three region masks (not necessarily
nested), so we feed each region mask R as the label map 3*R: label 3 belongs to WT, TC and ET, so get_TissueWiseSeg
returns exactly R. Only the file read is redirected (the module's `nib` is replaced by a shim that returns the current
region's array, spacing 1 x 1 x 1 mm); every metric computation, threshold and penalty is the official code.
--equivalence checks on a real label map that the redirected path gives the same numbers as the untouched file path.
"""
from __future__ import annotations

import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

METRICS_REPO = Path(os.environ.get("BRATS_METRICS_REPO", Path.home() / "vit_specialists/baselines/BraTS-2023-Metrics"))
sys.path.insert(0, str(METRICS_REPO))
import metrics as official  # noqa: E402  (the official metrics.py)

REGIONS = ("ET", "TC", "WT")
CHALLENGE = "BraTS-GLI"
_CURRENT = {}
_original_scores = official.get_LesionWiseScores
_real_nib = official.nib


class _Header:
    @staticmethod
    def get_zooms():
        return (1.0, 1.0, 1.0)


class _Image:
    def __init__(self, array):
        self.array, self.header = array, _Header()

    def get_fdata(self):
        return self.array.astype(np.float64)  # a fresh copy: get_TissueWiseSeg edits it in place


class _NibShim:
    @staticmethod
    def load(key):
        return _Image(3 * _CURRENT[key][_CURRENT["region"]].astype(np.uint8))


def _scores_for_region(prediction_seg, gt_seg, label_value, dil_factor):
    _CURRENT["region"] = label_value
    return _original_scores(prediction_seg, gt_seg, label_value, dil_factor)


def lesionwise(prediction: dict, truth: dict) -> dict:
    """prediction/truth: {"ET"|"TC"|"WT": bool array}. Returns {region_LW_Dice, region_LW_HD95, ...} from the official code."""
    _CURRENT.clear(); _CURRENT.update({"pred": prediction, "gt": truth})
    official.nib, official.get_LesionWiseScores = _NibShim, _scores_for_region
    try:
        table = official.get_LesionWiseResults("pred", "gt", CHALLENGE)
    finally:
        official.nib, official.get_LesionWiseScores = _real_nib, _original_scores
    out = {}
    for _, row in table.iterrows():
        region = row["Labels"]
        out[f"{region}_LW_Dice"] = float(row["LesionWise_Score_Dice"]); out[f"{region}_LW_HD95"] = float(row["LesionWise_Score_HD95"])
        out[f"{region}_LW_TP"], out[f"{region}_LW_FP"], out[f"{region}_LW_FN"] = int(row["Num_TP"]), int(row["Num_FP"]), int(row["Num_FN"])
    return out


def _unpack(entry) -> np.ndarray:
    shape = tuple(int(s) for s in entry["shape"])
    return np.unpackbits(entry["bits"], count=int(np.prod(shape))).reshape(shape).astype(bool)


def _case(path: Path) -> list[dict]:
    """One npz per scan: truth_shape/truth_bits and <row>__shape/<row>__bits for each model row (3 regions ET, TC, WT)."""
    data = np.load(path, allow_pickle=False)
    truth = _unpack({"shape": data["truth__shape"], "bits": data["truth__bits"]})
    truth = dict(zip(REGIONS, truth))
    rows = sorted({k.split("__")[0] for k in data.files} - {"truth"})
    out = []
    for name in rows:
        prediction = dict(zip(REGIONS, _unpack({"shape": data[f"{name}__shape"], "bits": data[f"{name}__bits"]})))
        out.append({"case_ID": path.stem, "row": name, **lesionwise(prediction, truth)})
    return out


def equivalence(pred_file: str, gt_file: str) -> float:
    """Max |difference| between the untouched official file path and our redirected region-mask path."""
    reference = official.get_LesionWiseResults(pred_file, gt_file, CHALLENGE).set_index("Labels")
    regions = {}
    for key, path in (("pred", pred_file), ("gt", gt_file)):
        labels = np.asarray(_real_nib.load(path).dataobj)
        regions[key] = {"ET": labels == 3, "TC": (labels == 1) | (labels == 3), "WT": labels > 0}
    ours = lesionwise(regions["pred"], regions["gt"])
    worst = 0.0
    for region in REGIONS:
        for theirs, mine in (("LesionWise_Score_Dice", "LW_Dice"), ("LesionWise_Score_HD95", "LW_HD95"), ("Num_TP", "LW_TP"),
                             ("Num_FP", "LW_FP"), ("Num_FN", "LW_FN"), ):
            worst = max(worst, abs(float(reference.loc[region, theirs]) - float(ours[f"{region}_{mine}"])))
    return worst


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--masks"); parser.add_argument("--out"); parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--equivalence", nargs=2, metavar=("PRED", "GT"))
    args = parser.parse_args()
    if args.equivalence:
        worst = equivalence(*args.equivalence)
        print(f"lesion-wise equivalence (official file path vs region-mask path): max |diff| {worst:.3e}")
        if worst > 1e-9:
            raise SystemExit("equivalence FAILED")
        return
    import csv
    files = sorted(Path(args.masks).glob("*.npz"))
    with Pool(args.workers) as pool:
        rows = [r for case in pool.imap(_case, files, chunksize=1) for r in case]
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(f"lesion-wise: {len(files)} scans, {len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
