"""B24 Stage 2: nnU-Net v2 inference on the 204 validation scans (nnunet env). Validation only.

  source baselines/nnunet/nnunet_env.sh
  python baselines/nnunet/b24_nnunet_predict.py --checkpoint checkpoint_best.pth --out DIR [--disable-tta] [--save-probabilities]

Same as `nnUNetv2_predict -d 240 -c 3d_fullres -f 0 -chk CKPT [--disable_tta] [--save_probabilities]` with the CLI's
defaults (tile step 0.5, Gaussian, mirroring unless disabled, everything on device, 3 preprocessing / 3 export processes),
via nnU-Net's own nnUNetPredictor.predict_from_files. Input = symlinks to the validation scans' four channels in the
raw dataset (only IDs from baselines/splits/val_ids.txt; the test split is never in the raw dataset). Output = nnU-Net's
own export: a region-based label map per scan (nnU-Net labels ED 1, NCR 2, ET 3) in the original geometry, and with
--save-probabilities the region sigmoid maps (.npz, channels WT, TC, ET) for the fusion rows.
Timing (pre-declared cost): GPU time of predict_sliding_window_return_logits (the forward incl. mirroring), CUDA-synced,
mean over scans excluding the first two; peak GPU memory; parameter count. Written to DIR/timing.json.
"""
import argparse
import json
import os
import time
from pathlib import Path

import torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

B24 = Path(os.environ["B24"])
FOLD_PARENT = Path(os.environ["nnUNet_results"]) / os.environ["DATASET_NAME"] / "nnUNetTrainer__nnUNetPlans__3d_fullres"
RAW = Path(os.environ["nnUNet_raw"]) / os.environ["DATASET_NAME"] / "imagesTr"


def validation_input(ids: list[str]) -> Path:
    folder = B24 / "nnunet/val_input"
    folder.mkdir(parents=True, exist_ok=True)
    for case in ids:
        for channel in range(4):
            link, target = folder / f"{case}_{channel:04d}.nii.gz", RAW / f"{case}_{channel:04d}.nii.gz"
            if not target.exists():
                raise SystemExit(f"missing raw image {target}")
            if not link.is_symlink():
                link.symlink_to(target)
    extra = {p.name.rsplit("_", 1)[0] for p in folder.glob("*.nii.gz")} - set(ids)
    if extra:
        raise SystemExit(f"val_input contains non-validation scans: {sorted(extra)[:5]}")
    return folder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True); parser.add_argument("--out", required=True)
    parser.add_argument("--disable-tta", action="store_true"); parser.add_argument("--save-probabilities", action="store_true")
    parser.add_argument("--cases", default=str(B24 / "splits/val_ids.txt"))
    args = parser.parse_args()
    ids = Path(args.cases).read_text().split()
    val_ids = set((B24 / "splits/val_ids.txt").read_text().split())
    if not set(ids) <= val_ids:
        raise SystemExit("only validation scans may be predicted in Stage 2")
    source = validation_input(ids)
    predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=not args.disable_tta,
                                perform_everything_on_device=True, device=torch.device("cuda", 0), verbose=False,
                                verbose_preprocessing=False, allow_tqdm=False)
    predictor.initialize_from_trained_model_folder(str(FOLD_PARENT), use_folds=(0,), checkpoint_name=args.checkpoint)
    seconds, forward = [], predictor.predict_sliding_window_return_logits

    def timed(image):
        torch.cuda.synchronize(); start = time.perf_counter()
        result = forward(image)
        torch.cuda.synchronize(); seconds.append(time.perf_counter() - start)
        return result

    predictor.predict_sliding_window_return_logits = timed
    torch.cuda.reset_peak_memory_stats()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    predictor.predict_from_files(str(source), str(out), save_probabilities=args.save_probabilities, overwrite=True,
                                 num_processes_preprocessing=3, num_processes_segmentation_export=3)
    written = sorted(p.name[:-7] for p in out.glob("*.nii.gz"))
    if written != sorted(ids):
        raise SystemExit(f"expected {len(ids)} predictions, found {len(written)}")
    timing = {"checkpoint": args.checkpoint, "mirroring": not args.disable_tta, "scans": len(ids),
              "s_per_scan_excl_first2": sum(seconds[2:]) / max(len(seconds) - 2, 1),
              "peak_gpu_mem_gib": torch.cuda.max_memory_allocated() / 2**30,
              "params": sum(p.numel() for p in predictor.network.parameters())}
    (out / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")
    print(json.dumps(timing))


if __name__ == "__main__":
    main()
