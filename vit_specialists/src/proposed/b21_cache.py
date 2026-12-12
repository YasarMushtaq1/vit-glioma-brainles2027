"""Lossless on-disk cache of BraTS volumes after the baseline's pre-normalisation transforms.

The baseline pipeline is LoadImage -> EnsureChannelFirst -> (ET/TC/WT conversion) -> Orientation(RAS)
-> Spacing(1 mm) -> crop/flip -> NormalizeIntensity(nonzero, channel-wise) -> intensity scale/shift.
Everything up to Spacing is deterministic, so it is run once here and stored exactly:
images as int16 when integer-valued (most BraTS scans), otherwise float32 (some follow-up scans
are stored as float), ET/TC/WT labels as uint8. Random crops are then
read through a memory map, and the remaining baseline transforms run on the crop as before.

Channel order is the baseline's MODALITY_COLUMNS: t1ce, t1, flair, t2 (files t1c, t1n, t2f, t2w).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from monai.transforms import Compose, EnsureChannelFirstd, EnsureTyped, LoadImaged, Orientationd, Spacingd

SUFFIXES = ("t1c", "t1n", "t2f", "t2w")  # == MODALITY_COLUMNS (t1ce, t1, flair, t2)


def case_files(case_dir: Path) -> list[str]:
    case = case_dir.name
    files = [case_dir / f"{case}-{suffix}.nii.gz" for suffix in SUFFIXES]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"{case}: missing {missing}")
    return [str(f) for f in files]


def image_only_transform() -> Compose:
    """The baseline's pre-normalisation steps for an image without a label."""
    return Compose([LoadImaged(keys="image"), EnsureChannelFirstd(keys="image"), EnsureTyped(keys="image"),
                    Orientationd(keys="image", axcodes="RAS"),
                    Spacingd(keys="image", pixdim=(1.0, 1.0, 1.0), mode="bilinear")])


def labelled_transform() -> Compose:
    """Exactly ``src.data.transforms._shared_before_normalization`` (image + ET/TC/WT label)."""
    from src.data.transforms import _shared_before_normalization
    return Compose(_shared_before_normalization())


def to_storage(image: torch.Tensor) -> np.ndarray:
    """int16 when the volume is integer-valued and fits (lossless), else float32 (some follow-up scans)."""
    array = image.detach().cpu().numpy().astype(np.float32)
    rounded = np.rint(array)
    if np.array_equal(array, rounded) and rounded.min() >= -32768 and rounded.max() <= 32767:
        return rounded.astype(np.int16)
    return array


def cache_case(record: dict, out_dir: Path, labelled: bool) -> dict:
    """record: {'image': [4 paths], 'label': path?, 'scan_id': str}. Writes <id>.npy (+ <id>_seg.npy)."""
    case = record["scan_id"]; out_dir.mkdir(parents=True, exist_ok=True)
    image_path, label_path = out_dir / f"{case}.npy", out_dir / f"{case}_seg.npy"
    if image_path.exists() and (not labelled or label_path.exists()):
        return {"scan_id": case, "status": "exists"}
    data = (labelled_transform() if labelled else image_only_transform())(dict(record))
    image = to_storage(data["image"])
    tmp = image_path.with_suffix(".tmp.npy"); np.save(tmp, image); tmp.replace(image_path)
    row = {"scan_id": case, "status": "written", "shape": list(image.shape), "dtype": str(image.dtype)}
    if labelled:
        label = data["label"].detach().cpu().numpy()
        if label.shape[0] != 3 or not np.isin(label, (0, 1)).all():
            raise ValueError(f"{case}: label is not binary ET/TC/WT")
        tmp = label_path.with_suffix(".tmp.npy"); np.save(tmp, label.astype(np.uint8)); tmp.replace(label_path)
        row["foreground_voxels"] = int(label[2].sum())
    return row


def load_image(path: Path, mmap: bool = True) -> np.ndarray:
    return np.load(path, mmap_mode="r" if mmap else None)
