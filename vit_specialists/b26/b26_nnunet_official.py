"""B26 step 2 (nnunet env, 1 GPU): nnU-Net primary on the 219 official validation scans, with region probabilities saved.

  source baselines/nnunet/nnunet_env.sh && python b26/b26_nnunet_official.py

Exactly the B24 primary row's inference (baselines/nnunet/b24_nnunet_predict.py settings: Dataset240 fold 0,
checkpoint_best, tile step 0.5, Gaussian, mirroring, everything on device, 3 + 3 processes), via nnU-Net's own
predict_from_files. Input = symlinks to the official images under nnU-Net's channel names (0000 t1n, 0001 t1c, 0002 t2w,
0003 t2f, as in b24_nnunet_convert.py). Output: b26_work/nnunet_official/<case>.nii.gz (nnU-Net labels ED 1, NCR 2,
ET 3, original geometry) and <case>.npz (sigmoid WT, TC, ET). Checks: 219 label maps and 219 probability files.
"""
import os
from pathlib import Path

import torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

ROOT = Path(__file__).resolve().parents[1]
EXTRACTED = ROOT / "data/official_val/extracted"
WORK = ROOT / "b26_work"
FOLD_PARENT = Path(os.environ["nnUNet_results"]) / "Dataset240_BraTS23GLI_oursplit" / "nnUNetTrainer__nnUNetPlans__3d_fullres"
CHANNELS = ("t1n", "t1c", "t2w", "t2f")


def main():
    cases = sorted(p for p in EXTRACTED.rglob("BraTS-GLI-*") if p.is_dir() and len(p.name.split("-")) == 4)
    if len(cases) != 219:
        raise SystemExit(f"expected 219 cases, found {len(cases)}")
    source = WORK / "nnunet_official_input"; source.mkdir(parents=True, exist_ok=True)
    for case in cases:
        for i, ch in enumerate(CHANNELS):
            link, target = source / f"{case.name}_{i:04d}.nii.gz", case / f"{case.name}-{ch}.nii.gz"
            if not link.is_symlink():
                link.symlink_to(target)
    out = WORK / "nnunet_official"; out.mkdir(parents=True, exist_ok=True)
    predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True, perform_everything_on_device=True,
                                device=torch.device("cuda", 0), verbose=False, verbose_preprocessing=False, allow_tqdm=False)
    predictor.initialize_from_trained_model_folder(str(FOLD_PARENT), use_folds=(0,), checkpoint_name="checkpoint_best.pth")
    predictor.predict_from_files(str(source), str(out), save_probabilities=True, overwrite=False,
                                 num_processes_preprocessing=3, num_processes_segmentation_export=3)
    labels, probs = list(out.glob("*.nii.gz")), list(out.glob("*.npz"))
    if len(labels) != 219 or len(probs) != 219:
        raise SystemExit(f"expected 219 + 219 outputs, found {len(labels)} + {len(probs)}")
    print("nnU-Net official validation: 219 label maps and 219 probability files")


if __name__ == "__main__":
    main()
