"""B26 diagnostic (b16 env, CPU; validation only, read-only): how much do BraTS label maps change our non-nested rows?
For each row's validation masks (results/baselines/b24_val/<row>/masks), compare standard Dice of the raw region masks
with two nestings a label map can represent: extension (ET; TC|ET; WT|TC|ET -- the B26 export as written) and trimming
(ET&TC&WT; TC&WT; WT). Writes results/b26_official_validation/nesting_diagnostic.json. Changes nothing."""
import json
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results/baselines/b24_val"
IDS = (ROOT / "baselines/splits/val_ids.txt").read_text().split()
ROWS = ["ours_b16"] + [f"ours_tier_{t}_seed{s}" for t in "abc" for s in (3, 4, 5)] + [f"fusion_nnunet_vit_seed{s}" for s in (3, 4, 5)]
REG = ("ET", "TC", "WT")
def unpack(e, k):
    sh = tuple(int(x) for x in e[k + "__shape"]); return np.unpackbits(e[k + "__bits"], count=int(np.prod(sh))).reshape(sh).astype(bool)
def dice(p, g):
    d = int(p.sum()) + int(g.sum()); return float("nan") if d == 0 else 2.0 * int((p & g).sum()) / d
def one(job):
    row, c = job
    e = np.load(R / row / "masks" / f"{c}.npz"); p, g = unpack(e, "pred"), unpack(e, "truth")
    et, tc, wt = p
    variants = {"raw": [et, tc, wt], "extension": [et, tc | et, wt | tc | et], "trimming": [et & tc & wt, tc & wt, wt]}
    return {"row": row, "case": c, "ref": [bool(g[i].any()) for i in range(3)],
            "non_nested_voxels": int(((tc | et) != tc).sum() + ((wt | tc | et) != wt).sum()),
            **{k: [dice(v[i], g[i]) for i in range(3)] for k, v in variants.items()}}
def main():
    with Pool(24) as pool:
        res = pool.map(one, [(r, c) for r in ROWS for c in IDS], chunksize=4)
    out = {}
    for r in ROWS:
        rr = [x for x in res if x["row"] == r]
        o = {"non_nested_voxels": sum(x["non_nested_voxels"] for x in rr), "scans_affected": sum(x["non_nested_voxels"] > 0 for x in rr)}
        for k in ("extension", "trimming"):
            for i, reg in enumerate(REG):
                keep = [x for x in rr if x["ref"][i]]
                diffs = [x[k][i] - x["raw"][i] for x in keep]
                o[f"{k}_{reg}_mean_change"] = float(np.mean([x[k][i] for x in keep]) - np.mean([x["raw"][i] for x in keep]))
                o[f"{k}_{reg}_worst_scan_change"] = float(max(diffs, key=abs))
                o[f"{k}_{reg}_scans_over_2e-3"] = int(sum(abs(d) > 2e-3 for d in diffs))
        out[r] = o
        print(r, json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in o.items()}), flush=True)
    (ROOT / "results/b26_official_validation/nesting_diagnostic.json").write_text(json.dumps(out, indent=1) + "\n")
if __name__ == "__main__":
    main()
