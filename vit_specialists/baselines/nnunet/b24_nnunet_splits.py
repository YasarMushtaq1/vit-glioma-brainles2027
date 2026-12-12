"""B24: custom splits_final.json with a single fold 0 = our split (train 792 / val 204), matched by case ID.

  source baselines/nnunet/nnunet_env.sh && python baselines/nnunet/b24_nnunet_splits.py
"""
import json
import os
from pathlib import Path

B24 = Path(os.environ["B24"])
target = Path(os.environ["nnUNet_preprocessed"]) / os.environ["DATASET_NAME"] / "splits_final.json"
ids = {s: (B24 / f"splits/{s}_ids.txt").read_text().split() for s in ("train", "val")}
cases = {p.name[:-7] for p in (Path(os.environ["nnUNet_raw"]) / os.environ["DATASET_NAME"] / "labelsTr").glob("*.nii.gz")}
assert len(ids["train"]) == 792 and len(ids["val"]) == 204 and not set(ids["train"]) & set(ids["val"])
assert cases == set(ids["train"]) | set(ids["val"]), "raw dataset must be exactly train+val"
target.write_text(json.dumps([{"train": sorted(ids["train"]), "val": sorted(ids["val"])}], indent=1) + "\n")
print(f"wrote {target}: fold 0 train {len(ids['train'])}, val {len(ids['val'])}")
