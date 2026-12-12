"""B24 Stage 0: verify the project split and export it for the baseline frameworks (which run in their own envs).

  source ~/vit_specialists/env.sh && python baselines/b24_splits.py

Reads train.csv and val.csv through the same `manifest()` used by b22_test / B23 test, which checks each CSV's SHA-256
against split_metadata.json (manifest_sha256) and the split-mapping hash. Test scans are not read or exported.
Writes baselines/splits/{train,val}_ids.txt and trainval_records.json (absolute paths of the four modalities + seg),
and results/baselines/b24_split_check.json.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src  # noqa: E402
from experiments.evaluate_b22_test import manifest, sha256  # noqa: E402

OUT = ROOT / "baselines/splits"
SUFFIX = {"t1n": "-t1n.nii.gz", "t1c": "-t1c.nii.gz", "t2w": "-t2w.nii.gz", "t2f": "-t2f.nii.gz"}
EXPECTED = {"train": 792, "val": 204}


def records(split: str) -> list[dict]:
    rows = []
    for record in manifest(split):  # raises unless the CSV hash matches split_metadata.json
        paths = {k: next(str(Path(p).resolve()) for p in record["image"] if str(p).endswith(s)) for k, s in SUFFIX.items()}
        rows.append({"scan_id": record["scan_id"], "patient_group_id": record["patient_group_id"], "split": split,
                     **paths, "seg": str(Path(record["label"]).resolve())})
    if len(rows) != EXPECTED[split]:
        raise RuntimeError(f"{split}: expected {EXPECTED[split]} scans, found {len(rows)}")
    return rows


def main():
    meta = json.loads((src.B16_ROOT / "data/splits/split_metadata.json").read_text())
    data = {split: records(split) for split in EXPECTED}
    ids = {split: [r["scan_id"] for r in rows] for split, rows in data.items()}
    groups = {split: {r["patient_group_id"] for r in rows} for split, rows in data.items()}
    if set(ids["train"]) & set(ids["val"]) or groups["train"] & groups["val"]:
        raise RuntimeError("train/val overlap")
    missing = [p for rows in data.values() for r in rows for k, p in r.items() if k in (*SUFFIX, "seg") and not Path(p).is_file()]
    if missing:
        raise RuntimeError(f"{len(missing)} files missing, e.g. {missing[:3]}")
    OUT.mkdir(parents=True, exist_ok=True)
    for split in EXPECTED:
        (OUT / f"{split}_ids.txt").write_text("\n".join(ids[split]) + "\n")
    (OUT / "trainval_records.json").write_text(json.dumps(data["train"] + data["val"], indent=1) + "\n")
    check = {"manifest_sha256_recorded": {s: meta["manifest_sha256"][s] for s in EXPECTED},
             "manifest_sha256_verified": {s: sha256(src.B16_ROOT / f"data/splits/{s}.csv") for s in EXPECTED},
             "split_mapping_sha256": meta["split_mapping_sha256"],
             "scans": {s: len(ids[s]) for s in EXPECTED}, "patient_groups": {s: len(groups[s]) for s in EXPECTED},
             "train_val_overlap": 0, "test_scans_exported": 0,
             "exported_sha256": {f.name: sha256(f) for f in sorted(OUT.iterdir())}}
    if check["manifest_sha256_recorded"] != check["manifest_sha256_verified"]:
        raise RuntimeError("split hash mismatch")
    result = ROOT / "results/baselines/b24_split_check.json"
    result.parent.mkdir(parents=True, exist_ok=True)
    result.write_text(json.dumps(check, indent=2) + "\n")
    print(json.dumps(check, indent=2))


if __name__ == "__main__":
    main()
