"""B26 step 3 (b16 env, 1 GPU): region masks of our frozen rows and of nnU-Net + ViT on the 219 official validation scans.

  source ~/vit_specialists/env.sh && python b26/b26_predict_ours.py

Rows (pre-declared in results/b26_official_validation/predeclaration.md), each written as packed ET/TC/WT masks in our
evaluator space to b26_work/masks_official/<row>/<case>.npz:
  b16                       ET = (B9* + B14)/2 >= 0.5; TC, WT = B9* >= 0.5         (as rescored in addendum 09)
  tier_{a,b,c}_seed{3,4,5}  experiments/evaluate_b23_tiers.tier_masks (imported unchanged)
  nnunet_vit_seed{3,4,5}    1/2 nnU-Net primary + 1/2 ViT base per region, >= 0.5 (addendum 08 rule)
Inputs: data/cache/gli_offval/<case>.npy (b26_prepare.py; same transform as our validation cache), normalised exactly like
ValidationVolumes (NormalizeIntensity nonzero, channel-wise). Members loaded and run exactly as in B23. nnU-Net member:
b26_work/nnunet_official/<case>.npz moved into our space exactly as baselines/b24_fusion_val.nnunet_probabilities does;
check per scan: its decoding equals nnU-Net's own exported label map read through our label branch (0 voxels differ).
CNN checkpoint hashes before = after. No label is read (none exists).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from monai.data import MetaTensor
from monai.transforms import LoadImage, NormalizeIntensity, Orientation, Spacing

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baselines.b24_fusion_val import nnunet_decoded  # noqa: E402
from baselines.b24_metrics import REGIONS, pack  # noqa: E402
from baselines.b24_score_val import prediction  # noqa: E402  (nnU-Net labels -> our ET/TC/WT masks, as scored in B24)
from experiments.evaluate_b23_tiers import SEEDS, TIERS, load_vit, runs, tier_masks  # noqa: E402
from src.proposed.cnn_members import cnn_probabilities, integrity, load_b14, load_b9star  # noqa: E402
from src.proposed.vit_seg_training import vit_probabilities  # noqa: E402

CACHE = ROOT / "data/cache/gli_offval"
WORK = ROOT / "b26_work"
NNUNET = WORK / "nnunet_official"
OUT = WORK / "masks_official"
KEY = {TIERS[0]: "a", TIERS[1]: "b", TIERS[2]: "c"}


def nnunet_probabilities(case: str) -> torch.Tensor:
    """Same steps as baselines/b24_fusion_val.nnunet_probabilities, for the official output folder."""
    reference = LoadImage(image_only=True)(str(NNUNET / f"{case}.nii.gz"))
    p = np.load(NNUNET / f"{case}.npz")["probabilities"]
    p = np.ascontiguousarray(p[[2, 1, 0]].transpose(0, 3, 2, 1)).astype(np.float32)
    if p.shape[1:] != tuple(reference.shape):
        raise RuntimeError(f"{case}: probabilities {p.shape} vs label map {tuple(reference.shape)}")
    t = MetaTensor(torch.from_numpy(p), affine=reference.affine, meta=dict(reference.meta))
    return torch.as_tensor(Spacing(pixdim=(1.0, 1.0, 1.0), mode="bilinear")(Orientation(axcodes="RAS")(t)))


class Scans(torch.utils.data.Dataset):
    def __init__(self, ids):
        self.ids, self.norm = ids, NormalizeIntensity(nonzero=True, channel_wise=True)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        case = self.ids[i]
        image = torch.from_numpy(np.load(CACHE / f"{case}.npy").astype(np.float32))
        p_nn = nnunet_probabilities(case)
        exported = prediction(NNUNET / f"{case}.nii.gz", "nnunet")
        return case, torch.as_tensor(self.norm(image)), p_nn, exported


def main():
    ids = sorted(p.stem for p in CACHE.glob("*.npy"))
    if len(ids) != 219:
        raise SystemExit(f"expected 219 cached official scans, found {len(ids)}")
    rows = ["b16"] + [f"tier_{KEY[t]}_seed{s}" for t in TIERS for s in SEEDS] + [f"nnunet_vit_seed{s}" for s in SEEDS]
    for r in rows:
        (OUT / r).mkdir(parents=True, exist_ok=True)
    before = integrity()
    b9, b14 = load_b9star(), load_b14()
    vits = {s: {"base": load_vit(runs(s)["base"], 3), **{r: load_vit(runs(s)[r], 1) for r in REGIONS}} for s in SEEDS}
    loader = torch.utils.data.DataLoader(Scans(ids), batch_size=1, shuffle=False, num_workers=8, collate_fn=lambda b: b[0])
    with torch.inference_mode():
        for index, (case, image, p_nn, exported) in enumerate(loader):
            if not torch.equal(nnunet_decoded(p_nn), exported):
                raise RuntimeError(f"{case}: nnU-Net probabilities do not decode to its exported label map")
            batch = image[None].cuda()
            p9, p14 = cnn_probabilities(b9, batch), cnn_probabilities(b14, batch)[0]
            if tuple(p9.shape[1:]) != tuple(p_nn.shape[1:]):
                raise RuntimeError(f"{case}: CNN {tuple(p9.shape)} vs nnU-Net {tuple(p_nn.shape)}: not one voxel space")
            masks = {"b16": torch.stack([((p9[0] + p14) / 2) >= 0.5, p9[1] >= 0.5, p9[2] >= 0.5])}
            p_nn = p_nn.cuda()
            for seed in SEEDS:
                base = vit_probabilities(vits[seed]["base"], image)
                spec = {r: vit_probabilities(vits[seed][r], image)[0] for r in REGIONS}
                for tier, m in tier_masks(p9, p14, base, spec).items():
                    masks[f"tier_{KEY[tier]}_seed{seed}"] = m
                masks[f"nnunet_vit_seed{seed}"] = (0.5 * p_nn + 0.5 * base) >= 0.5
            for name, m in masks.items():
                p = pack(m.cpu())
                np.savez_compressed(OUT / name / f"{case}.npz", pred__shape=p["shape"], pred__bits=p["bits"])
            if (index + 1) % 25 == 0:
                print(f"{index + 1}/219 scans", flush=True)
    if integrity() != before:
        raise RuntimeError("CNN checkpoint hashes changed")
    (WORK / "predict_ours_checks.json").write_text(json.dumps({"scans": len(ids), "rows": rows,
        "nnunet_decoding_check": "219/219 exact", "cnn_hashes_unchanged": True}, indent=1) + "\n")
    print("done:", len(ids), "scans,", len(rows), "rows")


if __name__ == "__main__":
    main()
