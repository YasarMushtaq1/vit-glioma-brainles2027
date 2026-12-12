"""B1 addendum 07: verify that SegMamba's unpacked training arrays (*.npy, *_seg.npy) equal the arrays inside their
.npz originals, write a manifest, and (with --delete) delete only the .npy files. The .npz and .pkl files are kept."""
import hashlib, json, random, sys, time
from pathlib import Path
import numpy as np

D = Path.home() / "vit_specialists/baselines/segmamba/work/data/fullres/train"
OUT = Path.home() / "vit_specialists/results/b25_b1/addendum_07_segmamba_npy_manifest.json"
npz = sorted(D.glob("*.npz")); npy = sorted(D.glob("*.npy"))
cases = [p.stem for p in npz]
expected = {f"{c}.npy" for c in cases} | {f"{c}_seg.npy" for c in cases}
names = {p.name for p in npy}
assert names == expected, f"unexpected npy set: extra {sorted(names - expected)[:5]} missing {len(expected - names)}"
sample = random.Random(7).sample(cases, 10)
checks = []
for c in sample:
    z = np.load(D / f"{c}.npz")
    a, s = np.load(D / f"{c}.npy", mmap_mode="r"), np.load(D / f"{c}_seg.npy", mmap_mode="r")
    ok = np.array_equal(z["data"], a) and np.array_equal(z["seg"], s)
    checks.append({"case": c, "data_and_seg_equal": bool(ok)})
    assert ok, c
files = [{"file": p.name, "bytes": p.stat().st_size, "source_npz": p.name.replace("_seg.npy", ".npy").replace(".npy", ".npz")}
         for p in npy]
man = {"folder": str(D), "created_unix": time.time(), "npz_kept": len(npz), "pkl_kept": len(list(D.glob("*.pkl"))),
       "npy_files": len(files), "npy_bytes": sum(f["bytes"] for f in files), "equality_checks": checks,
       "how_to_restore": "SegMamba's light_training unpack_dataset (or np.save of npz['data'] / npz['seg'])",
       "files": files, "deleted": False}
if "--delete" in sys.argv:
    for p in npy:
        p.unlink()
    man["deleted"] = True; man["deleted_unix"] = time.time()
OUT.write_text(json.dumps(man, indent=1))
print(json.dumps({k: v for k, v in man.items() if k != "files"}, indent=1))
