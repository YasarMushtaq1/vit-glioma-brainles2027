"""B25/B1 R8 (pre-declaration §3.3; nnunet env, 1 GPU): run the ResEnc L base on the 204 validation scans.

  source baselines/nnunet/nnunet_env.sh
  python b25/b1_resencl_infer.py --out DIR

Dataset251 (ResEnc L preset, nnUNetResEncUNetLPlans, 3d_fullres), fold 0 = our split (validation = fold 0's held-out set,
never trained on), checkpoint_best.pth, mirroring, nnU-Net defaults (tile step 0.5, Gaussian), probabilities saved (.npz,
channels WT, TC, ET). Same predictor settings and input folder as b1_fold_infer.py (the 204 validation scans only;
checked). Timing (cost, §9): GPU time of the sliding-window forward incl. mirroring, CUDA-synced, mean excluding the first
two.
"""
import argparse
import json
import os
import time
from pathlib import Path

import torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

B24 = Path(os.environ["B24"])
MODEL = Path(os.environ["nnUNet_results"]) / "Dataset251_BraTS23GLI_resencl/nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres"
SOURCE = B24 / "nnunet/val_input"


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--out", required=True)
    args = parser.parse_args()
    ids = sorted((B24 / "splits/val_ids.txt").read_text().split())
    present = sorted({p.name.rsplit("_", 1)[0] for p in SOURCE.glob("*.nii.gz")})
    if present != ids or len(list(SOURCE.glob("*.nii.gz"))) != 4 * len(ids):
        raise SystemExit("validation input folder does not hold exactly the 204 validation scans x 4 channels")
    splits = json.loads((Path(os.environ["nnUNet_preprocessed"]) / "Dataset251_BraTS23GLI_resencl/splits_final.json").read_text())
    if sorted(splits[0]["val"]) != ids:
        raise SystemExit("Dataset251 fold 0 held-out set is not exactly the 204 validation scans")
    predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True, perform_everything_on_device=True,
                                device=torch.device("cuda", 0), verbose=False, verbose_preprocessing=False, allow_tqdm=False)
    predictor.initialize_from_trained_model_folder(str(MODEL), use_folds=(0,), checkpoint_name="checkpoint_best.pth")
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
    timing = {"model": "ResEnc L (Dataset251, fold 0)", "checkpoint": "checkpoint_best.pth", "mirroring": True,
              "scans": len(ids), "s_per_scan_excl_first2": sum(seconds[2:]) / max(len(seconds) - 2, 1),
              "params": sum(p.numel() for p in predictor.network.parameters())}
    (out / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")
    print(json.dumps(timing), flush=True)


if __name__ == "__main__":
    main()
