"""B24 Stage 2 (addendum 09): SegMamba validation inference for the selection runs and reported rows (segmamba env, 1 GPU).
Validation only: only IDs in baselines/splits/val_ids.txt are accepted.

  source baselines/segmamba/segmamba_env.sh
  python $B24/segmamba/b24_segmamba_stage2.py --checkpoint CKPT --out DIR [--no-mirror] [--save-probabilities]

Identical to the Stage 0 script b24_segmamba_predict.py (imported, unchanged: model, official Predictor, sliding window,
mirroring, predict_raw_probability, argmax over the 4 labels, official un-crop, saved with the scan's geometry).
--save-probabilities additionally writes <case>.npz: softmax over the 4 labels of the same mirrored, resampled logits
(float16, SimpleITK array order z, y, x, original grid). The official predict_noncrop_probability writes into a uint8
array (fine for labels, it would zero probabilities), so the probabilities are placed into the original grid with the same
bounding box in a float array (outside the crop: background = 1). Check on every scan: argmax of the saved probabilities
equals the saved label map exactly. Timing (s/scan excluding the first two, peak memory, params) -> timing.json.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b24_segmamba_predict as stage0  # noqa: E402  (unchanged Stage 0 code: load_model, official modules)

B24 = Path(os.environ["B24"])
DATA = Path(os.environ["SEGMAMBA_WORK"]) / "data/fullres/train"


def uncrop_float(probabilities: np.ndarray, properties) -> np.ndarray:
    shape = [int(s.item()) if isinstance(s, torch.Tensor) else int(s) for s in properties["shape_before_cropping"]]
    out = np.zeros([probabilities.shape[0], *shape], dtype=np.float32); out[0] = 1.0
    b = properties["bbox_used_for_cropping"]
    out[:, b[0][0]:b[0][1], b[1][0]:b[1][1], b[2][0]:b[2][1]] = probabilities
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True); parser.add_argument("--out", required=True)
    parser.add_argument("--no-mirror", action="store_true"); parser.add_argument("--save-probabilities", action="store_true")
    args = parser.parse_args()
    ids = (B24 / "splits/val_ids.txt").read_text().split()
    seg_of = {r["scan_id"]: r["seg"] for r in json.loads((B24 / "splits/trainval_records.json").read_text())}
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    dataset = stage0.MedicalDataset([str(DATA / f"{i}.npz") for i in ids], test=True)
    model = stage0.load_model(args.checkpoint)
    window = stage0.SlidingWindowInferer(roi_size=stage0.official.patch_size, sw_batch_size=2, overlap=0.5, progress=False, mode="gaussian")
    predictor = stage0.Predictor(window_infer=window, mirror_axes=None if args.no_mirror else [0, 1, 2])
    torch.cuda.reset_peak_memory_stats(); seconds = []
    for index, case in enumerate(ids):
        item = dataset[index]; properties = item["properties"]
        image = torch.from_numpy(np.asarray(item["data"]))[None].float()
        torch.cuda.synchronize(); start = time.perf_counter()
        logits = predictor.maybe_mirror_and_predict(image, model, device="cuda:0")
        logits = predictor.predict_raw_probability(logits, properties=properties)
        labels = logits.argmax(dim=0).cpu().numpy().astype(np.uint8)
        labels = predictor.predict_noncrop_probability(labels, properties)
        torch.cuda.synchronize(); seconds.append(time.perf_counter() - start)
        reference = sitk.ReadImage(seg_of[case])
        if tuple(reversed(labels.shape)) != reference.GetSize():
            raise RuntimeError(f"{case}: prediction {labels.shape} vs original grid {reference.GetSize()}")
        image_out = sitk.GetImageFromArray(labels); image_out.CopyInformation(reference)
        sitk.WriteImage(image_out, str(out / f"{case}.nii.gz"))
        if args.save_probabilities:
            probs = uncrop_float(torch.softmax(logits.float(), dim=0).cpu().numpy(), properties)
            if not np.array_equal(probs.argmax(0).astype(np.uint8), labels):
                differ = int((probs.argmax(0) != labels).sum())
                raise RuntimeError(f"{case}: argmax of saved probabilities differs from the label map ({differ} voxels)")
            np.savez_compressed(out / f"{case}.npz", probabilities=probs.astype(np.float16))
    timing = {"scans": len(ids), "mirror": not args.no_mirror, "checkpoint": args.checkpoint,
              "s_per_scan_excl_first2": float(np.mean(seconds[2:])), "peak_gpu_mem_gib": torch.cuda.max_memory_allocated() / 2**30,
              "params": sum(p.numel() for p in model.parameters())}
    (out / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")
    print(json.dumps(timing))


if __name__ == "__main__":
    main()
