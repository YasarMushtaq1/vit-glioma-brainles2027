"""B25 Part A, step 1 (b16 env, 1 GPU): collect per-scan maps for the nnU-Net error diagnosis. Validation only.

  source ~/vit_specialists/env.sh
  python b25/b25_collect.py

For each of the 204 validation scans writes results/b25_diagnosis/cache/<case>.npz with, all in our evaluator space
(the B24 voxel space, ET/TC/WT channel order):
  truth          packed ground-truth masks (hash checked against results/baselines/b24_val/truth_check.json)
  nnunet         packed nnU-Net primary masks (B24 row nnunet_primary, as scored)
  nnunet_prob    nnU-Net primary region probabilities, float16 (B24 saved sigmoid maps, moved into our space with the
                 unchanged B24 function baselines/b24_fusion_val.nnunet_probabilities; decoding them reproduces the
                 exported masks exactly -- checked on every scan)
  vit_s3/4/5     packed ViT base masks (frozen no-MAE base, seeds 3/4/5, as in B23; per-scan Dice checked vs recorded, 2e-3)
  vit_prob_mean  mean of the three ViT base probability maps, float16
  brain          packed brain mask (any of the four cached input channels non-zero)
No model is trained or changed; no test scan is read (only val ids are accepted).
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baselines.b24_fusion_val import nnunet_decoded, nnunet_probabilities  # noqa: E402
from baselines.b24_metrics import REGIONS, case_dice, pack, unpack  # noqa: E402
from experiments.evaluate_b23_tiers import load_vit, runs  # noqa: E402
from src.proposed.vit_seg_training import CACHE, ValidationVolumes, split_ids, vit_probabilities  # noqa: E402

SEEDS = (3, 4, 5)
B24 = ROOT / "results/baselines/b24_val"
OUT = ROOT / "results/b25_diagnosis/cache"
RESULTS = ROOT / "results/proposed_method"


class Scans(torch.utils.data.Dataset):
    def __init__(self, ids):
        self.volumes = ValidationVolumes(ids)

    def __len__(self):
        return len(self.volumes)

    def __getitem__(self, index):
        case, image, label = self.volumes[index]
        raw = np.load(CACHE / "gli_val" / f"{case}.npy")
        return case, image, label, nnunet_probabilities(case), torch.from_numpy((raw != 0).any(0))


def packed(prefix: str, masks: torch.Tensor) -> dict:
    p = pack(masks)
    return {f"{prefix}__shape": p["shape"], f"{prefix}__bits": p["bits"]}


def main():
    ids = split_ids("val")
    if sorted(ids) != sorted((ROOT / "baselines/splits/val_ids.txt").read_text().split()) or len(ids) != 204:
        raise SystemExit("validation id lists differ")
    truth_check = json.loads((B24 / "truth_check.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    names = {s: runs(s)["base"] for s in SEEDS}
    recorded = {s: {r["case_ID"]: r for r in csv.DictReader((RESULTS / names[s] / "per_case_metrics.csv").open())} for s in SEEDS}
    vits = {s: load_vit(names[s], 3) for s in SEEDS}
    worst = 0.0
    loader = torch.utils.data.DataLoader(Scans(ids), batch_size=1, shuffle=False, num_workers=8, collate_fn=lambda b: b[0])
    with torch.inference_mode():
        for index, (case, image, label, p_nn, brain) in enumerate(loader):
            if (OUT / f"{case}.npz").exists():
                continue
            truth = label.bool()
            if hashlib.sha256(pack(truth)["bits"].tobytes()).hexdigest() != truth_check["truth_sha256"][case]:
                raise RuntimeError(f"{case}: ground truth differs from the B24 truth check")
            entry = np.load(B24 / "nnunet_primary/masks" / f"{case}.npz")
            exported = torch.from_numpy(unpack({"shape": entry["pred__shape"], "bits": entry["pred__bits"]}))
            if not torch.equal(nnunet_decoded(p_nn), exported):
                raise RuntimeError(f"{case}: nnU-Net probabilities do not decode to the exported masks")
            record = {**packed("truth", truth), **packed("nnunet", exported), **packed("brain", brain[None]),
                      "nnunet_prob": p_nn.numpy().astype(np.float16)}
            prob_sum = None
            for seed in SEEDS:
                prob = vit_probabilities(vits[seed], image)
                mask = prob >= 0.5
                for i, region in enumerate(REGIONS):
                    value, reference = case_dice(mask[i], truth[i].cuda()), float(recorded[seed][case][f"{region}_Dice"])
                    if np.isnan(value) and np.isnan(reference):
                        continue
                    difference = abs(value - reference) if np.isfinite(value) and np.isfinite(reference) else float("inf")
                    worst = max(worst, difference)
                    if difference > 2e-3:
                        raise RuntimeError(f"{case}: seed {seed} ViT base {region} {value:.6f} vs recorded {reference:.6f}")
                record.update(packed(f"vit_s{seed}", mask.cpu()))
                prob_sum = prob if prob_sum is None else prob_sum + prob
            record["vit_prob_mean"] = (prob_sum / len(SEEDS)).cpu().numpy().astype(np.float16)
            np.savez_compressed(OUT / f"{case}.npz", **record)
            if (index + 1) % 25 == 0:
                print(f"{index + 1}/204 scans", flush=True)
    (OUT.parent / "collect_checks.json").write_text(json.dumps({
        "scans": len(ids), "truth_hash_check": "204/204 equal", "nnunet_decoding_check": "204/204 exact",
        "vit_per_scan_worst_difference": worst, "vit_runs": names, "test_scans_accessed": 0}, indent=2) + "\n")
    print(f"done; ViT worst per-scan Dice difference {worst:.2e}")


if __name__ == "__main__":
    main()
