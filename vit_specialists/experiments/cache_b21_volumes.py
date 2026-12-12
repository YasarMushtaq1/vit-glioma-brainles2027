"""Build the lossless volume cache (see src/proposed/b21_cache.py) for B21 (all ViT stages).

Sets: gli_train, gli_val (labelled, from the frozen split CSVs) and MEN/PED training + validation
images (unlabelled, MAE only). The GLI test split is never read: GLI cases come only from
train.csv and val.csv. Shard with --shard i --num-shards n for parallel CPU jobs.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src  # noqa: E402
from src.data.brats_dataset import load_manifest  # noqa: E402
from src.proposed.b21_cache import cache_case, case_files  # noqa: E402

CACHE = ROOT / "data/cache"
EXTERNAL = ROOT / "data/external"
EXTERNAL_SETS = ("MEN_train", "MEN_val", "PED_train", "PED_val")


def records(set_name: str) -> tuple[list[dict], bool]:
    if set_name in ("gli_train", "gli_val"):
        split = set_name.split("_")[1]
        return load_manifest(src.B16_ROOT / f"data/splits/{split}.csv", project_root=src.B16_ROOT), True
    folder = EXTERNAL / set_name
    cases = sorted(p for p in folder.iterdir() if p.is_dir())
    return [{"image": case_files(c), "scan_id": c.name} for c in cases], False


def work(item):
    record, out_dir, labelled = item
    try:
        return cache_case(record, Path(out_dir), labelled)
    except Exception as error:  # noqa: BLE001 - reported per case
        return {"scan_id": record["scan_id"], "status": "error", "detail": str(error)[:300]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sets", nargs="+", choices=("gli_train", "gli_val") + EXTERNAL_SETS)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    a = p.parse_args()
    for set_name in a.sets:
        rows, labelled = records(set_name)
        rows = rows[a.shard::a.num_shards]
        items = [(r, str(CACHE / set_name), labelled) for r in rows]
        with ProcessPoolExecutor(a.workers) as pool:
            results = list(pool.map(work, items, chunksize=2))
        errors = [r for r in results if r["status"] == "error"]
        log = CACHE / f"{set_name}_shard{a.shard}of{a.num_shards}.json"
        log.parent.mkdir(parents=True, exist_ok=True); log.write_text(json.dumps(results, indent=1) + "\n")
        print(f"{set_name}: {len(results)} cases, {len(errors)} errors, test_access=0", flush=True)
        for e in errors[:10]:
            print("  ERROR", e, flush=True)


if __name__ == "__main__":
    main()
