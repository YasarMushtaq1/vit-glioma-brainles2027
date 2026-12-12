"""The volume cache must reproduce the baseline's evaluation input exactly (after normalisation)."""
from pathlib import Path

import numpy as np
import pytest
import torch
from monai.transforms import NormalizeIntensity

import src
from src.data.brats_dataset import load_manifest
from src.data.transforms import build_validation_transforms

CACHE = Path(__file__).resolve().parents[1] / "data/cache/gli_val"
_ALL = load_manifest(src.B16_ROOT / "data/splits/val.csv", project_root=src.B16_ROOT)
_BUILT = all((CACHE / f"{r['scan_id']}.npy").exists() for r in _ALL)
# two scans plus the first follow-up scan stored as float32 (the rest are int16)
_FLOAT = [r for r in _ALL if _BUILT and np.load(CACHE / f"{r['scan_id']}.npy", mmap_mode="r").dtype == np.float32][:1]
RECORDS = _ALL[:2] + _FLOAT
pytestmark = pytest.mark.skipif(not _BUILT, reason="gli_val cache not built yet")


@pytest.mark.parametrize("record", RECORDS, ids=lambda r: r["scan_id"])
def test_cache_matches_baseline_validation_transform(record):
    reference = build_validation_transforms()(dict(record))
    image = torch.from_numpy(np.load(CACHE / f"{record['scan_id']}.npy").astype(np.float32))
    label = np.load(CACHE / f"{record['scan_id']}_seg.npy")
    normalised = NormalizeIntensity(nonzero=True, channel_wise=True)(image)
    assert normalised.shape == reference["image"].shape
    assert torch.allclose(torch.as_tensor(normalised), torch.as_tensor(reference["image"]).float(), atol=1e-5)
    assert np.array_equal(label, np.asarray(reference["label"]).astype(np.uint8))
