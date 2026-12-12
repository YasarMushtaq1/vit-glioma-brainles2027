"""B25/B1 (pre-declaration §3.2; nnunet env, 1 GPU): run ONE Dataset250 fold model on the 204 validation scans.

  source baselines/nnunet/nnunet_env.sh
  python b25/b1_fold_infer.py --fold F --out DIR

Official recipe: 3d_fullres, final checkpoint of the fold (checkpoint_final.pth), mirroring, nnU-Net defaults (tile step
0.5, Gaussian), probabilities saved (.npz, channels WT, TC, ET). Same predictor settings as
baselines/nnunet/b24_nnunet_predict.py. Input = the existing B24 validation input folder (symlinks to the 204 validation
scans only; checked). The fold models never saw a validation or test scan (Dataset250 = the 792 training scans).
Timing (cost, §9): GPU time of the sliding-window forward incl. mirroring, CUDA-synced, mean excluding the first two.
"""
import argparse
import json
import os
import time
from pathlib import Path

import torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

B24 = Path(os.environ["B24"])
FOLDS = Path(os.environ["nnUNet_results"]) / "Dataset250_BraTS23GLI_train792/nnUNetTrainer__nnUNetPlans__3d_fullres"
SOURCE = B24 / "nnunet/val_input"


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--fold", type=int, required=True); parser.add_argument("--out", required=True)
    args = parser.parse_args()
    ids = sorted((B24 / "splits/val_ids.txt").read_text().split())
    present = sorted({p.name.rsplit("_", 1)[0] for p in SOURCE.glob("*.nii.gz")})
    if present != ids or len(list(SOURCE.glob("*.nii.gz"))) != 4 * len(ids):
        raise SystemExit("validation input folder does not hold exactly the 204 validation scans x 4 channels")
    predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True, perform_everything_on_device=True,
                                device=torch.device("cuda", 0), verbose=False, verbose_preprocessing=False, allow_tqdm=False)
    predictor.initialize_from_trained_model_folder(str(FOLDS), use_folds=(args.fold,), checkpoint_name="checkpoint_final.pth")
    seconds, forward = [], predictor.predict_sliding_window_return_logits

    def timed(image):
        torch.cuda.synchronize(); start = time.perf_counter()
        result = forward(image)
        torch.cuda.synchronize(); seconds.append(time.perf_counter() - start)
        return result

    predictor.predict_sliding_window_return_logits = timed
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    predictor.predict_from_files(str(SOURCE), str(out), save_probabilities=True, overwrite=True,
                                 num_processes_preprocessing=3, num_processes_segmentation_export=3)
    written = sorted(p.name[:-7] for p in out.glob("*.nii.gz"))
    if written != ids or sorted(p.stem for p in out.glob("*.npz")) != ids:
        raise SystemExit(f"expected 204 predictions with probabilities, found {len(written)}")
    timing = {"fold": args.fold, "checkpoint": "checkpoint_final.pth", "mirroring": True, "scans": len(ids),
              "s_per_scan_excl_first2": sum(seconds[2:]) / max(len(seconds) - 2, 1),
              "params": sum(p.numel() for p in predictor.network.parameters())}
    (out / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")
    print(json.dumps(timing), flush=True)


if __name__ == "__main__":
    main()
