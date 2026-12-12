"""B25/B1: create the two new nnU-Net datasets (pre-declaration §3). Dataset240 (B24) is only read, never modified.

  source baselines/nnunet/nnunet_env.sh && python b25/b1_datasets.py raw        # before plan_and_preprocess
  source baselines/nnunet/nnunet_env.sh && python b25/b1_datasets.py splits     # after plan_and_preprocess

Dataset250_BraTS23GLI_train792: the 792 training scans only (baselines/splits/train_ids.txt), symlinked from Dataset240's
  raw folder; 5 folds grouped by patient (5-digit subject ID): sorted unique patient IDs, patient i -> fold i mod 5.
Dataset251_BraTS23GLI_resencl: all 996 cases of Dataset240 (symlinks) with Dataset240's own splits_final.json (fold 0 =
  our split), for the ResEnc L base.
"""
import json
import os
import shutil
import sys
from pathlib import Path

RAW, PRE = Path(os.environ["nnUNet_raw"]), Path(os.environ["nnUNet_preprocessed"])
SRC = "Dataset240_BraTS23GLI_oursplit"
D250, D251 = "Dataset250_BraTS23GLI_train792", "Dataset251_BraTS23GLI_resencl"
ROOT = Path(__file__).resolve().parents[1]


def link_dataset(name: str, cases: list[str]):
    src, dst = RAW / SRC, RAW / name
    for sub in ("imagesTr", "labelsTr"):
        (dst / sub).mkdir(parents=True, exist_ok=True)
    for case in cases:
        for ch in range(4):
            target = (src / "imagesTr" / f"{case}_{ch:04d}.nii.gz").resolve()
            link = dst / "imagesTr" / f"{case}_{ch:04d}.nii.gz"
            if not link.is_symlink():
                link.symlink_to(target)
        target, link = (src / "labelsTr" / f"{case}.nii.gz").resolve(), dst / "labelsTr" / f"{case}.nii.gz"
        if not link.is_symlink():
            link.symlink_to(target)
    meta = json.loads((src / "dataset.json").read_text())
    meta["numTraining"] = len(cases); meta["reference"] = f"B25/B1 {name}: derived from {SRC} (symlinks)"
    (dst / "dataset.json").write_text(json.dumps(meta, indent=4) + "\n")
    found = sorted(p.name[:-7] for p in (dst / "labelsTr").glob("*.nii.gz"))
    if found != sorted(cases):
        raise SystemExit(f"{name}: label set mismatch")
    print(f"{name}: {len(cases)} cases linked")


def main():
    train = (ROOT / "baselines/splits/train_ids.txt").read_text().split()
    val = set((ROOT / "baselines/splits/val_ids.txt").read_text().split())
    if len(train) != 792 or val & set(train):
        raise SystemExit("train ids invalid")
    src_cases = sorted(p.name[:-7] for p in (RAW / SRC / "labelsTr").glob("*.nii.gz"))
    if sys.argv[1] == "raw":
        link_dataset(D250, train)
        link_dataset(D251, src_cases)
    elif sys.argv[1] == "splits":
        patients = sorted({c.split("-")[2] for c in train})
        fold_of = {p: i % 5 for i, p in enumerate(patients)}
        splits = [{"train": sorted(c for c in train if fold_of[c.split("-")[2]] != f),
                   "val": sorted(c for c in train if fold_of[c.split("-")[2]] == f)} for f in range(5)]
        for s in splits:
            if {c.split("-")[2] for c in s["train"]} & {c.split("-")[2] for c in s["val"]}:
                raise SystemExit("patient overlap between folds")
        out = PRE / D250 / "splits_final.json"
        out.write_text(json.dumps(splits, indent=2) + "\n")
        print("Dataset250 folds (train/val):", [(len(s["train"]), len(s["val"])) for s in splits])
        shutil.copyfile(PRE / SRC / "splits_final.json", PRE / D251 / "splits_final.json")
        print("Dataset251 splits = Dataset240 splits (fold 0 = our split)")
    else:
        raise SystemExit("usage: raw | splits")


if __name__ == "__main__":
    main()
