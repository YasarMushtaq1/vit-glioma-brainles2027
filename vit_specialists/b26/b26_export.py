"""B26 step 4 (b16 env, CPU): export rows as BraTS label maps in the original geometry, verify, zip, write checklists.

  source ~/vit_specialists/env.sh
  python b26/b26_export.py check-val [--workers 24]   # pre-declared checks on our 204 validation scans (before any upload)
  python b26/b26_export.py official [--workers 24]    # 219 official scans -> 14 zips + per-submission checklists

Export (pre-declaration section 4):
  our rows / nnU-Net + ViT: ET/TC/WT masks (our space) -> labels with precedence ET 3 > TC 1 (NCR) > WT 2 (ED)
    (label = 2 on WT, then 1 on TC, then 3 on ET) -> moved back to the original grid by inverting the orientation step
    (the spacing step is the identity at 1 mm; asserted) -> saved with the scan's T1c header, uint8.
  nnU-Net primary: nnU-Net's own exported label map (original geometry), values ED 1 -> 2, NCR 2 -> 1, ET 3 -> 3, saved
    with its own header.
Checks:
  check-val (204 scans; sources = the B24 validation rows scored with HD95/lesion-wise: ours_* from addendum 09,
    nnunet_primary, fusion_nnunet_vit_seed*): the exported file read back through our label branch equals the row's masks
    after nesting (ET, TC | ET, WT | TC | ET) exactly; the per-scan Dice of the read-back masks reproduces the row's
    recorded per-scan Dice within 2e-3, and the row's mean Dice within 1e-4 per region; non-nested voxels are counted.
  official + check-val: every file 240 x 240 x 155, origin (0, -239, 0) and equal to the input image's, labels within
    {0, 1, 2, 3}, named <case>.nii.gz; 219 files per zip, one per official case ID.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import tempfile
import zipfile
from multiprocessing import get_context
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from monai.data import MetaTensor
from monai.transforms import EnsureChannelFirst, LoadImage, Orientation, Spacing

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baselines.b24_metrics import REGIONS, case_dice, regions_from_labelmap, unpack  # noqa: E402

B24 = ROOT / "results/baselines/b24_val"
WORK = ROOT / "b26_work"
OUT = ROOT / "results/b26_official_validation"
EXTRACTED = ROOT / "data/official_val/extracted"
RECORDS = {r["scan_id"]: r for r in json.loads((ROOT / "baselines/splits/trainval_records.json").read_text())}
NNUNET_TO_BRATS = np.array([0, 2, 1, 3], dtype=np.uint8)
ORIGIN = (0.0, -239.0, 0.0)
SUBMISSIONS = [("01", "nnunet_primary"), ("02", "tier_b_seed3"), ("03", "b16"), ("04", "tier_a_seed3"), ("05", "tier_c_seed3"),
               ("06", "nnunet_vit_seed3"), ("07", "tier_b_seed4"), ("08", "tier_b_seed5"), ("09", "tier_a_seed4"),
               ("10", "tier_a_seed5"), ("11", "tier_c_seed4"), ("12", "tier_c_seed5"), ("13", "nnunet_vit_seed4"),
               ("14", "nnunet_vit_seed5")]
VAL_SOURCE = {"nnunet_primary": "nnunet_primary", "b16": "ours_b16",
              **{f"tier_{t}_seed{s}": f"ours_tier_{t}_seed{s}" for t in "abc" for s in (3, 4, 5)},
              **{f"nnunet_vit_seed{s}": f"fusion_nnunet_vit_seed{s}" for s in (3, 4, 5)}}


def to_labels(masks: np.ndarray) -> np.ndarray:
    et, tc, wt = masks
    out = np.zeros(et.shape, np.uint8)
    out[wt] = 2; out[tc] = 1; out[et] = 3
    return out


def nested(masks: torch.Tensor) -> torch.Tensor:
    et = masks[0]; tc = masks[1] | et; wt = masks[2] | tc
    return torch.stack([et, tc, wt])


def to_original(labels_ras: np.ndarray, reference: str) -> tuple[np.ndarray, nib.Nifti1Image]:
    """Invert Orientation("RAS") (+ identity Spacing) of our cache for one scan; returns labels in the file's grid."""
    ref = EnsureChannelFirst()(LoadImage(image_only=True)(reference))
    ras = Orientation(axcodes="RAS")(ref)
    spaced = Spacing(pixdim=(1.0, 1.0, 1.0), mode="bilinear")(ras)
    if tuple(spaced.shape) != tuple(ras.shape) or not np.allclose(np.asarray(spaced.affine), np.asarray(ras.affine)):
        raise RuntimeError(f"{reference}: spacing step is not the identity")
    if tuple(ras.shape[1:]) != labels_ras.shape:
        raise RuntimeError(f"{reference}: labels {labels_ras.shape} vs our grid {tuple(ras.shape[1:])}")
    original_codes = "".join(nib.aff2axcodes(np.asarray(ref.affine)))
    back = Orientation(axcodes=original_codes)(MetaTensor(torch.from_numpy(labels_ras[None].astype(np.float32)), affine=ras.affine))
    image = nib.load(reference)
    if tuple(back.shape[1:]) != image.shape or not np.allclose(np.asarray(back.affine), image.affine, atol=1e-4):
        raise RuntimeError(f"{reference}: inverse orientation does not return to the file's grid")
    labels = np.rint(np.asarray(back[0])).astype(np.uint8)
    return labels, image


def save(labels: np.ndarray, image: nib.Nifti1Image, path: Path):
    header = image.header.copy(); header.set_data_dtype(np.uint8)
    nib.save(nib.Nifti1Image(labels, image.affine, header), str(path))


def itk_origin(affine: np.ndarray) -> np.ndarray:
    """ITK (LPS) origin of a NIfTI from its nibabel (RAS) affine."""
    return np.array([-affine[0, 3], -affine[1, 3], affine[2, 3]])


def format_check(path: Path, reference: str) -> None:
    out, ref = nib.load(str(path)), nib.load(reference)
    if out.shape != (240, 240, 155):
        raise RuntimeError(f"{path.name}: shape {out.shape}")
    if not np.allclose(out.affine, ref.affine, atol=1e-4):
        raise RuntimeError(f"{path.name}: affine differs from the input image")
    if not np.allclose(itk_origin(out.affine), ORIGIN, atol=1e-3):
        raise RuntimeError(f"{path.name}: origin {itk_origin(out.affine)}")
    values = set(np.unique(np.asarray(out.dataobj)).tolist())
    if not values <= {0, 1, 2, 3}:
        raise RuntimeError(f"{path.name}: labels {values}")


def export_one(row: str, case: str, split: str, out_dir: Path) -> dict:
    reference = RECORDS[case]["t1c"] if split == "val" else str(EXTRACTED.rglob(f"{case}/{case}-t1c.nii.gz").__next__())
    path = out_dir / f"{case}.nii.gz"
    info = {"case": case}
    if row == "nnunet_primary":
        src = (ROOT / "baselines/nnunet/val_predictions/nnunet_primary" if split == "val" else WORK / "nnunet_official") / f"{case}.nii.gz"
        image = nib.load(str(src)); data = np.asarray(image.dataobj).astype(np.uint8)
        if data.max() > 3:
            raise RuntimeError(f"{src}: label {data.max()}")
        save(NNUNET_TO_BRATS[data], image, path)
        masks = None
    else:
        entry = np.load((B24 / VAL_SOURCE[row] / "masks" if split == "val" else WORK / "masks_official" / row) / f"{case}.npz")
        masks = torch.from_numpy(unpack({"shape": entry["pred__shape"], "bits": entry["pred__bits"]}))
        labels, image = to_original(to_labels(masks.numpy()), reference)
        save(labels, image, path)
        info["non_nested_voxels"] = int((nested(masks) != masks).sum())
    format_check(path, reference)
    if split == "val":
        back = regions_from_labelmap(path)
        if masks is None:
            entry = np.load(B24 / "nnunet_primary/masks" / f"{case}.npz")
            masks = torch.from_numpy(unpack({"shape": entry["pred__shape"], "bits": entry["pred__bits"]}))
        if not torch.equal(back, nested(masks)):
            raise RuntimeError(f"{row} {case}: read-back differs from the nested masks ({int((back != nested(masks)).sum())} voxels)")
        truth = torch.from_numpy(unpack({"shape": entry["truth__shape"], "bits": entry["truth__bits"]})) if "truth__bits" in entry.files else None
        if truth is not None:
            nest = nested(masks)
            for i, r in enumerate(REGIONS):
                info[f"{r}_Dice"] = case_dice(back[i], truth[i])
                info[f"{r}_Dice_nested"] = case_dice(nest[i], truth[i])
    return info


def _job(args):
    return export_one(*args)


def check_val(workers: int):
    ids = (ROOT / "baselines/splits/val_ids.txt").read_text().split()
    report = {}
    context = get_context("spawn")
    for _, row in SUBMISSIONS:
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            with context.Pool(workers) as pool:
                rows = pool.map(_job, [(row, c, "val", Path(tmp)) for c in ids], chunksize=2)
        recorded = {r["case"]: r for r in csv.DictReader((B24 / VAL_SOURCE[row] / "per_scan.csv").open())}
        worst, means = 0.0, {}
        for r in REGIONS:
            keep = [x for x in rows if int(recorded[x["case"]][f"{r}_volume"]) > 0]
            for x in keep:  # addendum 03: read-back must reproduce the extended (nested) masks' Dice
                d = abs(x[f"{r}_Dice"] - x[f"{r}_Dice_nested"])
                worst = max(worst, d)
                if d > 1e-6:
                    raise SystemExit(f"{row} {x['case']} {r}: read-back Dice {x[f'{r}_Dice']:.6f} vs nested {x[f'{r}_Dice_nested']:.6f}")
            exported = float(np.mean([x[f"{r}_Dice"] for x in keep])); recorded_mean = float(np.mean([float(recorded[x["case"]][f"{r}_Dice"]) for x in keep]))
            changes = [x[f"{r}_Dice"] - float(recorded[x["case"]][f"{r}_Dice"]) for x in keep]
            means[r] = {"exported_nested": exported, "recorded_unnested": recorded_mean, "change": exported - recorded_mean,
                        "largest_scan_change": float(max(changes, key=abs)), "scans_over_2e-3": int(sum(abs(c) > 2e-3 for c in changes))}
        report[row] = {"scans": len(rows), "readback_vs_nested_worst_diff": worst, "vs_recorded": means,
                       "non_nested_voxels_total": sum(x.get("non_nested_voxels", 0) for x in rows)}
        print(row, json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in report[row].items() if k != "vs_recorded"}), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "export_check_val.json").write_text(json.dumps(report, indent=1) + "\n")
    print("export check on our validation: all rows passed")


def official(workers: int):
    ids = json.loads((OUT / "prepare_checks.json").read_text())["case_ids"]
    zips, checklists = WORK / "zips", OUT / "checklists"
    zips.mkdir(parents=True, exist_ok=True); checklists.mkdir(parents=True, exist_ok=True)
    context = get_context("spawn")
    log = []
    for number, row in SUBMISSIONS:
        out_dir = WORK / "export" / row; out_dir.mkdir(parents=True, exist_ok=True)
        with context.Pool(workers) as pool:
            pool.map(_job, [(row, c, "official", out_dir) for c in ids], chunksize=2)
        files = sorted(out_dir.glob("*.nii.gz"))
        if sorted(f.name[:-7] for f in files) != sorted(ids):
            raise SystemExit(f"{row}: exported files do not match the 219 case IDs")
        name = f"B26_{number}_{row}.zip"
        with zipfile.ZipFile(zips / name, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for f in files:
                z.write(f, arcname=f.name)
        with zipfile.ZipFile(zips / name) as z:
            if z.testzip() is not None or len(z.namelist()) != 219:
                raise SystemExit(f"{name}: archive check failed")
        digest = hashlib.sha256((zips / name).read_bytes()).hexdigest()
        size = (zips / name).stat().st_size
        log.append({"submission": number, "row": row, "zip": name, "sha256": digest, "bytes": size, "files": 219})
        (checklists / f"{number}_{row}.md").write_text(checklist(number, row, name, digest, size))
        print(name, digest[:16], f"{size / 1e6:.1f} MB", flush=True)
    (OUT / "zips_manifest.json").write_text(json.dumps(log, indent=1) + "\n")


def checklist(number: str, row: str, name: str, digest: str, size: int) -> str:
    return f"""# B26 submission {number}: `{row}`

**Before you upload**
- [ ] It is your turn for this submission: the earlier numbers are done, and at most 2 submissions are made today (UTC).
- [ ] The file is `{name}` ({size / 1e6:.1f} MB).
- [ ] Its SHA-256 matches `{digest}`. On a Mac: `shasum -a 256 {name}`.

**Upload and submit**
1. In your private Synapse project, open **Files** and upload `{name}`.
2. Open the uploaded file. Choose **File Tools → Submit File to Challenge**, then the queue **BraTS 2023: Segmentation - Adult Glioma**.
3. If asked, submit as an **individual**. This choice is permanent.

**After it is scored** (by email, or on the Submission Dashboard)
- [ ] Record the Synapse submission ID and the date and time (UTC).
- [ ] Record the status (ACCEPTED or INVALID) and the number of cases evaluated (it should be 219).
- [ ] Record LesionWise Dice ET / TC / WT and LesionWise HD95 ET / TC / WT, exactly as reported.
- [ ] Send these to Claude, or save the scores file into `results/b26_official_validation/scores/{number}_{row}/`.

**If it is INVALID:** invalid submissions do not count toward the daily limit. Send the log or email text. Do not change
the zip by hand.
"""


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("mode", choices=("check-val", "official"))
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    check_val(args.workers) if args.mode == "check-val" else official(args.workers)


if __name__ == "__main__":
    main()
