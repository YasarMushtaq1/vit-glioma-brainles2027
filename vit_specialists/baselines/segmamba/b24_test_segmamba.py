"""B24 one-shot test (b24_test_plan.md): SegMamba preprocessing and inference on a list of scans (segmamba env, 1 GPU).

  source baselines/segmamba/segmamba_env.sh
  python $B24/segmamba/b24_test_segmamba.py --records RECORDS.json --work DIR --checkpoint CKPT --out DIR [--save-probabilities]

Preprocessing: the official step 1 layout (b24_segmamba_prepare.py: <case>/{t1n,t1c,t2w,t2f,seg}.nii.gz as symlinks)
inside DIR (a temporary work folder, deleted by the job afterwards), then the official MultiModalityPreprocessor.run with
the arguments of the official 2_preprocessing_mri.py (data_filenames, seg_filename, output_spacing [1, 1, 1],
all_labels [1, 2, 3]). Its normalisation is per scan (z-score per channel); the official plan() step only computes
statistics that run() does not use, so it is not called. Inference: identical to b24_segmamba_stage2.py (imported:
the unchanged Stage 0 model loading, official Predictor and SlidingWindowInferer, mirroring, predict_raw_probability,
argmax, official un-crop, saved with the scan's geometry; --save-probabilities: float16 softmax in the original grid with
the argmax check). Only the case list and the seg path for the geometry come from RECORDS instead of val_ids.txt.
Several checkpoints may be run on one preprocessed work folder (the job calls this once per checkpoint; --skip-prepare).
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
import b24_segmamba_stage2 as stage2  # noqa: E402  (imports the unchanged Stage 0 module as stage2.stage0)

stage0 = stage2.stage0
IMAGE_DIR = "ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
NAMES = ("t1n", "t1c", "t2w", "t2f", "seg")


def prepare(records: list[dict], work: Path):
    from light_training.preprocessing.preprocessors.preprocessor_mri import MultiModalityPreprocessor
    raw = work / "data/raw_data/BraTS2023" / IMAGE_DIR
    if raw.exists() and any(raw.iterdir()):
        raise SystemExit(f"{raw} is not empty")
    for r in records:
        case = raw / r["scan_id"]; case.mkdir(parents=True, exist_ok=True)
        for name in NAMES:
            if not r[name].endswith(f"-{name}.nii.gz"):
                raise SystemExit(f"{r['scan_id']}: {name} path {r[name]}")
            (case / f"{name}.nii.gz").symlink_to(r[name])
    cwd = os.getcwd(); os.chdir(work)  # the official preprocessor uses paths relative to the working directory
    try:
        MultiModalityPreprocessor(base_dir="./data/raw_data/BraTS2023/", image_dir=IMAGE_DIR,
                                  data_filenames=["t2w.nii.gz", "t2f.nii.gz", "t1n.nii.gz", "t1c.nii.gz"],
                                  seg_filename="seg.nii.gz").run(output_spacing=[1.0, 1.0, 1.0],
                                                                 output_dir="./data/fullres/train/", all_labels=[1, 2, 3])
    finally:
        os.chdir(cwd)


def predict(records: list[dict], work: Path, checkpoint: str, out: Path, save_probabilities: bool):
    ids = [r["scan_id"] for r in records]; seg_of = {r["scan_id"]: r["seg"] for r in records}
    data = work / "data/fullres/train"
    out.mkdir(parents=True, exist_ok=True)
    dataset = stage0.MedicalDataset([str(data / f"{i}.npz") for i in ids], test=True)
    model = stage0.load_model(checkpoint)
    window = stage0.SlidingWindowInferer(roi_size=stage0.official.patch_size, sw_batch_size=2, overlap=0.5, progress=False, mode="gaussian")
    predictor = stage0.Predictor(window_infer=window, mirror_axes=[0, 1, 2])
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
        if save_probabilities:
            probs = stage2.uncrop_float(torch.softmax(logits.float(), dim=0).cpu().numpy(), properties)
            if not np.array_equal(probs.argmax(0).astype(np.uint8), labels):
                raise RuntimeError(f"{case}: argmax of saved probabilities differs from the label map")
            np.savez_compressed(out / f"{case}.npz", probabilities=probs.astype(np.float16))
    timing = {"scans": len(ids), "mirror": True, "checkpoint": checkpoint,
              "s_per_scan_excl_first2": float(np.mean(seconds[2:])) if len(seconds) > 2 else None,
              "peak_gpu_mem_gib": torch.cuda.max_memory_allocated() / 2**30, "params": sum(p.numel() for p in model.parameters())}
    (out / f"timing_{Path(checkpoint).stem}_{ids[0]}.json").write_text(json.dumps(timing, indent=2) + "\n")
    print(f"SegMamba {Path(checkpoint).name}: {len(ids)} scans predicted", flush=True)  # no scores here


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", required=True); parser.add_argument("--work", required=True)
    parser.add_argument("--checkpoint", required=True); parser.add_argument("--out", required=True)
    parser.add_argument("--save-probabilities", action="store_true"); parser.add_argument("--skip-prepare", action="store_true")
    args = parser.parse_args()
    records, work = json.loads(Path(args.records).read_text()), Path(args.work)
    if not args.skip_prepare:
        prepare(records, work)
    predict(records, work, args.checkpoint, Path(args.out), args.save_probabilities)


if __name__ == "__main__":
    main()
