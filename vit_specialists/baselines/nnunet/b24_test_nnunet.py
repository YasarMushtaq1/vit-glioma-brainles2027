"""B24 one-shot test (b24_test_plan.md): nnU-Net primary inference on a list of scans (nnunet env, 1 GPU).

  source baselines/nnunet/nnunet_env.sh
  python baselines/nnunet/b24_test_nnunet.py --records RECORDS.json --input DIR --out DIR

The primary row exactly as on validation (b24_nnunet_predict.py, Stage 2 "nnunet_primary"): Dataset240, fold 0,
checkpoint_best.pth, mirroring, tile step 0.5, Gaussian, everything on device, 3 + 3 processes, region probabilities
saved (--save_probabilities). Only the input differs: symlinks in DIR (a temporary folder, deleted by the job afterwards)
to the four channels of the scans in RECORDS (channel order of Dataset240: 0000 t1n, 0001 t1c, 0002 t2w, 0003 t2f).
Used once for the 8 validation scans of the pipeline check and once for the 255 test scans.
"""
import argparse
import json
import os
import time
from pathlib import Path

import torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

FOLD_PARENT = Path(os.environ["nnUNet_results"]) / os.environ["DATASET_NAME"] / "nnUNetTrainer__nnUNetPlans__3d_fullres"
CHANNELS = ("t1n", "t1c", "t2w", "t2f")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", required=True); parser.add_argument("--input", required=True); parser.add_argument("--out", required=True)
    args = parser.parse_args()
    records = json.loads(Path(args.records).read_text())
    folder = Path(args.input); folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise SystemExit(f"{folder} is not empty")
    for r in records:
        for channel, name in enumerate(CHANNELS):
            if not r[name].endswith(f"-{name}.nii.gz"):
                raise SystemExit(f"{r['scan_id']}: {name} path {r[name]}")
            (folder / f"{r['scan_id']}_{channel:04d}.nii.gz").symlink_to(r[name])
    predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True, perform_everything_on_device=True,
                                device=torch.device("cuda", 0), verbose=False, verbose_preprocessing=False, allow_tqdm=False)
    predictor.initialize_from_trained_model_folder(str(FOLD_PARENT), use_folds=(0,), checkpoint_name="checkpoint_best.pth")
    seconds, forward = [], predictor.predict_sliding_window_return_logits

    def timed(image):
        torch.cuda.synchronize(); start = time.perf_counter()
        result = forward(image)
        torch.cuda.synchronize(); seconds.append(time.perf_counter() - start)
        return result

    predictor.predict_sliding_window_return_logits = timed
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    predictor.predict_from_files(str(folder), str(out), save_probabilities=True, overwrite=True,
                                 num_processes_preprocessing=3, num_processes_segmentation_export=3)
    ids = sorted(r["scan_id"] for r in records)
    if sorted(p.name[:-7] for p in out.glob("*.nii.gz")) != ids or sorted(p.stem for p in out.glob("*.npz")) != ids:
        raise SystemExit("not every scan has a label map and probabilities")
    timing = {"scans": len(ids), "checkpoint": "checkpoint_best.pth", "mirroring": True,
              "s_per_scan_excl_first2": sum(seconds[2:]) / max(len(seconds) - 2, 1),
              "peak_gpu_mem_gib": torch.cuda.max_memory_allocated() / 2**30,
              "params": sum(p.numel() for p in predictor.network.parameters())}
    (out / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")
    print(f"nnU-Net: {len(ids)} scans predicted", flush=True)  # no scores here


if __name__ == "__main__":
    main()
