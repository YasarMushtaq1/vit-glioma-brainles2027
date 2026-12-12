"""B25/B1 test (pre-declaration §2, §8; addendum 05): run one nnU-Net-family model on a list of scans (nnunet env, 1 GPU).

  source baselines/nnunet/nnunet_env.sh
  python b25/b1_test_infer.py --model fold0..fold4|resencl --records RECORDS.json --input DIR --out DIR

fold F: Dataset250 fold F, checkpoint_final.pth (as b1_fold_infer.py). resencl: Dataset251 fold 0, checkpoint_best.pth
(as b1_resencl_infer.py). Predictor settings identical to those scripts (mirroring, tile step 0.5, Gaussian,
probabilities saved). Input = symlinks in DIR (temporary) to the four channels of the scans in RECORDS (Dataset240/250/251
channel order 0000 t1n, 0001 t1c, 0002 t2w, 0003 t2f). Prints no score.
"""
import argparse
import json
import os
from pathlib import Path

import torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

RESULTS = Path(os.environ["nnUNet_results"])
MODELS = {**{f"fold{f}": (RESULTS / "Dataset250_BraTS23GLI_train792/nnUNetTrainer__nnUNetPlans__3d_fullres", f, "checkpoint_final.pth")
             for f in range(5)},
          "resencl": (RESULTS / "Dataset251_BraTS23GLI_resencl/nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres", 0, "checkpoint_best.pth")}
CHANNELS = ("t1n", "t1c", "t2w", "t2f")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=tuple(MODELS), required=True); parser.add_argument("--records", required=True)
    parser.add_argument("--input", required=True); parser.add_argument("--out", required=True)
    args = parser.parse_args()
    records = json.loads(Path(args.records).read_text())
    folder = Path(args.input); folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise SystemExit(f"{folder} is not empty")
    for r in records:
        for channel, name in enumerate(CHANNELS):
            if not r[name].endswith(f"-{name}.nii.gz"):
                raise SystemExit(f"{r['scan_id']}: {name} path")
            (folder / f"{r['scan_id']}_{channel:04d}.nii.gz").symlink_to(r[name])
    model_dir, fold, checkpoint = MODELS[args.model]
    predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True, perform_everything_on_device=True,
                                device=torch.device("cuda", 0), verbose=False, verbose_preprocessing=False, allow_tqdm=False)
    predictor.initialize_from_trained_model_folder(str(model_dir), use_folds=(fold,), checkpoint_name=checkpoint)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    predictor.predict_from_files(str(folder), str(out), save_probabilities=True, overwrite=True,
                                 num_processes_preprocessing=3, num_processes_segmentation_export=3)
    ids = sorted(r["scan_id"] for r in records)
    if sorted(p.name[:-7] for p in out.glob("*.nii.gz")) != ids or sorted(p.stem for p in out.glob("*.npz")) != ids:
        raise SystemExit("not every scan has a label map and probabilities")
    print(f"{args.model}: {len(ids)} scans predicted", flush=True)


if __name__ == "__main__":
    main()
