"""B26 step 1 (b16 env, CPU): unpack and verify the official BraTS 2023 GLI validation set, then cache it for our models.

  source ~/vit_specialists/env.sh && python b26/b26_prepare.py [--workers 16]

Input: data/official_val/ASNR-MICCAI-BraTS2023-GLI-Challenge-ValidationData.zip (syn51514110, downloaded with the owner's
token). Unpacked to data/official_val/extracted/. Checks: 219 case folders named BraTS-GLI-XXXXX-YYY, each with exactly
the four images t1c, t1n, t2f, t2w and no segmentation; no case ID overlaps our 996 train+val scans or our 255 test
scans (by scan ID and by 5-digit patient ID; reported, not fatal for patients); every image 240x240x155.
Cache: the image-only branch of our pre-normalisation transform (src/proposed/b21_cache.cache_case, labelled=False) into
data/cache/gli_offval/<case>.npy -- the same transform our validation volumes went through.
Writes results/b26_official_validation/prepare_checks.json.
"""
import argparse
import json
import sys
import zipfile
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src  # noqa: E402,F401
from src.proposed.b21_cache import SUFFIXES, cache_case, case_files  # noqa: E402

DATA = ROOT / "data/official_val"
ZIP = DATA / "ASNR-MICCAI-BraTS2023-GLI-Challenge-ValidationData.zip"
EXTRACTED = DATA / "extracted"
CACHE = ROOT / "data/cache/gli_offval"
OUT = ROOT / "results/b26_official_validation"


def case_dirs() -> list[Path]:
    return sorted(p for p in EXTRACTED.rglob("BraTS-GLI-*") if p.is_dir() and len(p.name.split("-")) == 4)


def check_and_cache(case_dir: Path) -> dict:
    files = sorted(f.name for f in case_dir.iterdir())
    expected = sorted(f"{case_dir.name}-{s}.nii.gz" for s in SUFFIXES)
    if files != expected:
        raise RuntimeError(f"{case_dir.name}: files {files}")
    shapes = {nib.load(str(case_dir / f)).shape for f in files}
    if shapes != {(240, 240, 155)}:
        raise RuntimeError(f"{case_dir.name}: shapes {shapes}")
    return cache_case({"image": case_files(case_dir), "scan_id": case_dir.name}, CACHE, labelled=False)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if not EXTRACTED.exists():
        with zipfile.ZipFile(ZIP) as z:
            names = z.namelist()
            if any(n.startswith("/") or ".." in n for n in names):
                raise SystemExit("unsafe paths in the archive")
            z.extractall(EXTRACTED)
    dirs = case_dirs()
    if len(dirs) != 219:
        raise SystemExit(f"expected 219 validation cases, found {len(dirs)}")
    ours = set((ROOT / "baselines/splits/train_ids.txt").read_text().split()) | set((ROOT / "baselines/splits/val_ids.txt").read_text().split())
    test_ids = set()
    test_csv = src.B16_ROOT / "data/splits/test.csv"
    if test_csv.exists():
        import csv
        test_ids = {r.get("scan_id") or r.get("case_ID") or next(iter(r.values())) for r in csv.DictReader(test_csv.open())}
    ids = [d.name for d in dirs]
    scan_overlap = sorted(set(ids) & (ours | test_ids))
    patients = {i.split("-")[2] for i in ids}
    patient_overlap = sorted(patients & {i.split("-")[2] for i in ours | test_ids})
    if scan_overlap:
        raise SystemExit(f"official validation scans overlap our data: {scan_overlap[:5]}")
    with Pool(args.workers) as pool:
        rows = pool.map(check_and_cache, dirs, chunksize=2)
    record = {"cases": len(ids), "case_ids": ids, "files_per_case": list(SUFFIXES), "segmentations_present": 0,
              "scan_id_overlap_with_our_data": scan_overlap, "patient_id_overlap_with_our_data": patient_overlap,
              "test_split_ids_checked": len(test_ids), "cache_dir": str(CACHE.relative_to(ROOT)),
              "cached": sum(r["status"] == "written" for r in rows), "already_cached": sum(r["status"] == "exists" for r in rows)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "prepare_checks.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "case_ids"}, indent=1))


if __name__ == "__main__":
    main()
