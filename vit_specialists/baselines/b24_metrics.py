"""B24 shared scoring (b16 env): map baseline label maps into our evaluator's space and score them like B22/B23.

Our evaluator's space is the one every B9*/B14/B16/B21-B23 score was computed in: the official BraTS NIfTI read by
MONAI's LoadImaged, labels converted to ET/TC/WT (ET = 3, TC = 1|3, WT = 1|2|3), Orientationd("RAS") and
Spacingd(1 mm, nearest) -- i.e. the label branch of `src.data.transforms._shared_before_normalization`. BraTS volumes are
240 x 240 x 155 at 1 mm, so this is the original image grid up to axis flips. A baseline's prediction, saved as a BraTS
label map (0/1/2/3) with the original image's geometry, goes through exactly the same label branch; the result is
compared voxel-for-voxel with the ground truth from the same branch.

Metrics (pre-declared in results/baselines/b24_predeclaration.md):
  standard Dice: case_dice per scan; aggregate = MONAI DiceMetric(include_background=True, reduction="mean_batch"),
                 i.e. mean over scans with a non-empty reference (identical to B22/B23);
  HD95: MONAI compute_hausdorff_distance(percentile=95) in mm, per region on scans with a non-empty reference;
        an empty prediction against a non-empty reference scores 373.13 mm (the BraTS penalty, image diagonal).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from monai.metrics import compute_hausdorff_distance
from monai.transforms import Compose, EnsureTyped, LoadImaged, Orientationd, Spacingd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src  # noqa: E402,F401
from src.data.transforms import ConvertToETTCWTd  # noqa: E402
from src.proposed.vit_seg_training import case_dice  # noqa: E402

REGIONS = ("ET", "TC", "WT")
HD95_EMPTY_PREDICTION = 373.13


def label_branch() -> Compose:
    """The label half of _shared_before_normalization (same transforms, same order, same parameters)."""
    return Compose([LoadImaged(keys=["label"]), EnsureTyped(keys=["label"]), ConvertToETTCWTd(keys="label"),
                    Orientationd(keys=["label"], axcodes="RAS"), Spacingd(keys=["label"], pixdim=(1.0, 1.0, 1.0), mode=("nearest",))])


_BRANCH = None


def regions_from_labelmap(path: str | Path) -> torch.Tensor:
    """(3, X, Y, Z) bool ET/TC/WT masks of a BraTS label-map NIfTI, in our evaluator space."""
    global _BRANCH
    _BRANCH = _BRANCH or label_branch()
    return torch.as_tensor(np.asarray(_BRANCH({"label": str(path)})["label"])) > 0.5


def hd95(prediction: torch.Tensor, truth: torch.Tensor) -> float:
    """HD95 (mm) of one binary region; NaN when the reference is empty (excluded, like Dice)."""
    if not bool(truth.any()):
        return float("nan")
    if not bool(prediction.any()):
        return HD95_EMPTY_PREDICTION
    value = compute_hausdorff_distance(prediction[None, None].float(), truth[None, None].float(), include_background=True,
                                       percentile=95, spacing=1.0)
    return float(value.item())


def score_case(prediction: torch.Tensor, truth: torch.Tensor) -> dict:
    """Per-scan Dice (NaN if both empty) and HD95 (NaN if reference empty) for ET, TC, WT."""
    if prediction.shape != truth.shape:
        raise RuntimeError(f"prediction {tuple(prediction.shape)} vs truth {tuple(truth.shape)}: not in one voxel space")
    out = {}
    for i, region in enumerate(REGIONS):
        out[f"{region}_Dice"] = case_dice(prediction[i], truth[i])
        out[f"{region}_HD95"] = hd95(prediction[i].cpu(), truth[i].cpu())
    return out


def aggregate(rows: list[dict]) -> dict:
    """Mean over scans with a non-empty reference (= DiceMetric mean_batch, which skips empty references)."""
    out = {}
    for region in REGIONS:
        keep = [r for r in rows if r[f"{region}_volume"] > 0]
        out[f"{region}_Dice"] = float(np.mean([r[f"{region}_Dice"] for r in keep]))  # never NaN: reference non-empty
        out[f"{region}_HD95"] = float(np.mean([r[f"{region}_HD95"] for r in keep]))
    out["Mean_Dice"] = float(np.mean([out[f"{r}_Dice"] for r in REGIONS]))
    out["Mean_HD95"] = float(np.mean([out[f"{r}_HD95"] for r in REGIONS]))
    return out


def pack(masks: torch.Tensor) -> dict:
    """Compact storage of (3, X, Y, Z) bool masks for the lesion-wise stage (separate env)."""
    array = masks.cpu().numpy().astype(bool)
    return {"shape": np.array(array.shape), "bits": np.packbits(array.ravel())}


def unpack(entry) -> np.ndarray:
    shape = tuple(int(s) for s in entry["shape"])
    return np.unpackbits(entry["bits"], count=int(np.prod(shape))).reshape(shape).astype(bool)
