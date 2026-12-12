"""B24: SegMamba inference with the official 4_predict.py pipeline, written as BraTS label maps in the original geometry.

  source baselines/segmamba/segmamba_env.sh
  python $B24/segmamba/b24_segmamba_predict.py --checkpoint CKPT --cases val_ids.txt --data DIR --out DIR [--no-mirror] [--limit N]

Official steps (4_predict.py, light_training/prediction.py): SegMamba(4, 4, [2,2,2,2], [48,96,192,384]); state dict via
filte_state_dict; SlidingWindowInferer(roi 128^3, sw_batch_size 2, overlap 0.5, gaussian); Predictor mirror_axes [0,1,2]
(test-time mirroring; --no-mirror sets None); maybe_mirror_and_predict -> predict_raw_probability (back to the
pre-resampling shape) -> argmax over the 4 labels -> predict_noncrop_probability (undo the nonzero crop) -> NIfTI.
The official script converts to TC/WT/ET channels before un-cropping; we un-crop the argmax label map instead (same
voxels, label-map form) and save it with the original scan's geometry (SimpleITK CopyInformation from the scan's seg),
so the project's evaluator can read it like any BraTS label map. No post-processing (official default postprocess=False).
Also writes timing.json (seconds per scan excluding the first two, peak GPU memory).
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

REPO = Path(os.environ["SEGMAMBA_REPO"]); B24 = Path(os.environ["B24"])
sys.path.insert(0, str(REPO))
spec = importlib.util.spec_from_file_location("segmamba_official_predict", REPO / "4_predict.py")
official = importlib.util.module_from_spec(spec); spec.loader.exec_module(official)
from light_training.dataloading.dataset import MedicalDataset  # noqa: E402
from light_training.prediction import Predictor  # noqa: E402
from model_segmamba.segmamba import SegMamba  # noqa: E402
from monai.inferers import SlidingWindowInferer  # noqa: E402


def load_model(checkpoint: str) -> torch.nn.Module:
    model = SegMamba(in_chans=4, out_chans=4, depths=[2, 2, 2, 2], feat_size=[48, 96, 192, 384])
    state = torch.load(checkpoint, map_location="cpu")
    state = state["model"] if "model" in state and "optimizer" in state else state
    model.load_state_dict(official.BraTSTrainer.filte_state_dict(None, state))
    return model.cuda().eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True); parser.add_argument("--cases", required=True)
    parser.add_argument("--data", required=True, help="folder with the official preprocessed <case>.npz/.npy/.pkl")
    parser.add_argument("--records", default=str(B24 / "splits/trainval_records.json"))
    parser.add_argument("--out", required=True); parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--gt-roundtrip", action="store_true",
                        help="check only: push the preprocessed (cropped) seg through the same un-crop/save path; must equal the original seg")
    args = parser.parse_args()
    ids = Path(args.cases).read_text().split()[: args.limit or None]
    seg_of = {r["scan_id"]: r["seg"] for r in json.loads(Path(args.records).read_text())}
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    dataset = MedicalDataset([str(Path(args.data) / f"{i}.npz") for i in ids], test=not args.gt_roundtrip)
    if args.gt_roundtrip:
        for index, case in enumerate(ids):
            item = dataset[index]
            seg = np.maximum(np.asarray(item["seg"][0]), 0).astype(np.uint8)  # the nonzero crop marks outside-brain voxels -1
            labels = Predictor.predict_noncrop_probability(seg, item["properties"])
            original = sitk.GetArrayFromImage(sitk.ReadImage(seg_of[case]))
            print(f"{case}: round-trip identical = {bool(np.array_equal(labels, original))}")
            if not np.array_equal(labels, original):
                raise SystemExit("GT round-trip FAILED")
        return
    model = load_model(args.checkpoint)
    window = SlidingWindowInferer(roi_size=official.patch_size, sw_batch_size=2, overlap=0.5, progress=False, mode="gaussian")
    predictor = Predictor(window_infer=window, mirror_axes=None if args.no_mirror else [0, 1, 2])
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
            raise RuntimeError(f"{case}: prediction {labels.shape} does not match the original grid {reference.GetSize()}")
        image_out = sitk.GetImageFromArray(labels); image_out.CopyInformation(reference)
        sitk.WriteImage(image_out, str(out / f"{case}.nii.gz"))
    timing = {"scans": len(ids), "mirror": not args.no_mirror, "checkpoint": args.checkpoint,
              "s_per_scan_excl_first2": float(np.mean(seconds[2:] if len(seconds) > 2 else seconds)),
              "peak_gpu_mem_gib": torch.cuda.max_memory_allocated() / 2**30,
              "params": sum(p.numel() for p in model.parameters())}
    (out / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")
    print(json.dumps(timing))


if __name__ == "__main__":
    main()
