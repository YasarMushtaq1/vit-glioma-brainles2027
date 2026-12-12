"""B24: build nnU-Net raw Dataset240_BraTS23GLI_oursplit from our 996 train+val scans only (no test scan).

  source baselines/nnunet/nnunet_env.sh && python baselines/nnunet/b24_nnunet_convert.py

Follows nnU-Net's own BraTS example (nnunetv2/dataset_conversion/Dataset137_BraTS21.py): channels 0000 T1 (t1n),
0001 T1ce (t1c), 0002 T2 (t2w), 0003 Flair (t2f); labels made continuous for region-based training with
ED -> 1, NCR -> 2, ET -> 3 and regions whole tumor (1,2,3), tumor core (2,3), enhancing tumor (3,),
regions_class_order (1, 2, 3). BraTS 2023 already labels ET as 3 (2021 used 4), so the map is 1->2, 2->1, 3->3.
Images are symlinked (not copied); labels are rewritten with SimpleITK + CopyInformation exactly as in Dataset137.
"""
import json
import os
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from nnunetv2.dataset_conversion.generate_dataset_json import generate_dataset_json

B24 = Path(os.environ["B24"])
OUT = Path(os.environ["nnUNet_raw"]) / os.environ["DATASET_NAME"]
CHANNELS = ("t1n", "t1c", "t2w", "t2f")


def convert_seg(in_file: str, out_file: Path):
    img = sitk.ReadImage(in_file)
    arr = sitk.GetArrayFromImage(img)
    if not set(np.unique(arr).tolist()) <= {0, 1, 2, 3}:
        raise RuntimeError(f"unexpected label in {in_file}")
    new = np.zeros_like(arr)
    new[arr == 3] = 3
    new[arr == 2] = 1
    new[arr == 1] = 2
    out = sitk.GetImageFromArray(new)
    out.CopyInformation(img)
    sitk.WriteImage(out, str(out_file))


def main():
    records = json.loads((B24 / "splits/trainval_records.json").read_text())
    assert len(records) == 996 and all(r["split"] in ("train", "val") for r in records)
    (OUT / "imagesTr").mkdir(parents=True, exist_ok=True); (OUT / "labelsTr").mkdir(parents=True, exist_ok=True)
    for r in records:
        case = r["scan_id"]
        for i, channel in enumerate(CHANNELS):
            link = OUT / "imagesTr" / f"{case}_{i:04d}.nii.gz"
            if not link.exists():
                link.symlink_to(r[channel])
        label = OUT / "labelsTr" / f"{case}.nii.gz"
        if not label.exists():
            convert_seg(r["seg"], label)
    generate_dataset_json(str(OUT), channel_names={0: "T1", 1: "T1ce", 2: "T2", 3: "Flair"},
                          labels={"background": 0, "whole tumor": (1, 2, 3), "tumor core": (2, 3), "enhancing tumor": (3,)},
                          num_training_cases=len(records), file_ending=".nii.gz", regions_class_order=(1, 2, 3),
                          license="BraTS 2023 GLI (Synapse syn51156910)", reference="B24: project split, train+val only",
                          dataset_release="1.0")
    print(f"{len(records)} cases written to {OUT}")


if __name__ == "__main__":
    main()
