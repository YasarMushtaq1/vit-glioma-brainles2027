"""B24: SegMamba step 1 (official 1_rename_mri_data.py) for our 996 train+val scans only, as symlinks.

  source baselines/segmamba/segmamba_env.sh && python $B24/segmamba/b24_segmamba_prepare.py && python $SEGMAMBA_REPO/2_preprocessing_mri.py

The official rename step renames BraTS-GLI-xxxxx-yyy-t2w.nii.gz -> t2w.nii.gz inside each case folder of
./data/raw_data/BraTS2023/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData/. We create that layout with symlinks so the
original data is untouched; the official 2_preprocessing_mri.py then runs unchanged from $SEGMAMBA_WORK.
"""
import json
import os
from pathlib import Path

B24 = Path(os.environ["B24"])
RAW = Path(os.environ["SEGMAMBA_WORK"]) / "data/raw_data/BraTS2023/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
records = json.loads((B24 / "splits/trainval_records.json").read_text())
assert len(records) == 996 and all(r["split"] in ("train", "val") for r in records)
for r in records:
    case = RAW / r["scan_id"]; case.mkdir(parents=True, exist_ok=True)
    for name in ("t1n", "t1c", "t2w", "t2f", "seg"):
        link = case / f"{name}.nii.gz"
        if not link.exists():
            link.symlink_to(r[name])
print(f"{len(os.listdir(RAW))} case folders in {RAW}")
