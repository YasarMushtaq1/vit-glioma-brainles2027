# B24 addendum 11: SegMamba + ViT fusion, geometry check changed after a failure (float16 ties)

Written 2026-12-05, after the failure and before the fusion rerun. Validation only; no test scan is read.
The change was approved by the owner on 2026-12-05, with the conditions below.

## What happened
- Job 60635 (`slurm/b24_stage2_segmamba.sbatch`, addendum 09) completed steps 1–3: checkpoint selection, the four
  SegMamba rows and their lesion-wise metric. These outputs are final and are not touched by this addendum.
- Step 4 (`baselines/b24_fusion_val_segmamba.py`, SegMamba + ViT base fusion) stopped on its pre-declared geometry check
  at BraTS-GLI-00054-000: "SegMamba probabilities do not reproduce the scored masks". No fusion row was completed.
- The geometry check rebuilt the label map as the argmax of the saved probability file and required it to equal the
  scored `segmamba_primary` masks exactly (0 voxels).

## Cause
- `b24_segmamba_stage2.py` checks, on every scan, that the argmax of the float32 softmax equals the saved label map
  (`<case>.nii.gz`), then saves the probabilities as **float16**.
- Rounding to float16 can make the two largest labels at a voxel equal. `numpy.argmax` then returns the lower label,
  which can differ from the float32 winner in the label map.
- Measured over all 204 validation scans (original grid): 5 voxels differ, one in each of 5 scans, and all 5 are exact
  float16 ties between the float16 argmax label and the label-map label.

| Scan | Voxel (z, y, x), original grid | Voxel (x, y, z), our 1 mm RAS space | float16 BG, NCR, ED, ET | float16 argmax | Label map (scored) |
|---|---|---|---|---|---|
| BraTS-GLI-00054-000 | 107, 124, 162 | 77, 115, 107 | 0.34229, 0.01070, 0.34229, 0.30469 | 0 (BG) | 2 (ED) |
| BraTS-GLI-00087-000 | 53, 105, 141 | 98, 134, 53 | 0.12238, 0.32202, 0.32202, 0.23364 | 1 (NCR) | 2 (ED) |
| BraTS-GLI-00172-000 | 67, 142, 154 | 85, 97, 67 | 0.23291, 0.24561, 0.26074, 0.26074 | 2 (ED) | 3 (ET) |
| BraTS-GLI-00187-000 | 74, 98, 126 | 113, 141, 74 | 0.29980, 0.24194, 0.29980, 0.15857 | 0 (BG) | 2 (ED) |
| BraTS-GLI-01419-000 | 84, 57, 86 | 153, 182, 84 | 0.40381, 0.40381, 0.09442, 0.09790 | 0 (BG) | 1 (NCR) |

## Change (made after the failure)
1. **Geometry check kept at 0 voxels**, but the reference is now the saved label map (`<case>.nii.gz`, the scored
   prediction), moved with the same nearest-neighbour Orientation/Spacing steps, instead of the argmax of the float16
   copy.
2. **New tie assertion:** at every voxel where the float16 argmax differs from the label map, the float16 probabilities
   of those two labels must be exactly equal and equal to the voxel's maximum. Any other mismatch aborts the run. Each
   tie voxel must also map one-to-one into our space.
3. **Recorded per tie voxel** in `results/baselines/b24_val/fusion_segmamba_checks.json`: the scan; both coordinates;
   the float16 probabilities; the SegMamba region probabilities; the scored SegMamba masks; the regions under either
   label; and for each seed the ViT probabilities, fused probabilities and fused masks.

The fusion rule, its inputs, the ViT checks and all tolerances are unchanged.

## How the fusion breaks the ties
It never has to. The fusion reads region probabilities from the float16 softmax:
- ET = p(ET)
- TC = p(NCR) + p(ET)
- WT = p(NCR) + p(ED) + p(ET)

The fused value is ½ SegMamba + ½ ViT ≥ 0.5 per region. No argmax over labels is taken, so the fusion input at a tie
voxel is the same whichever label wins the tie: no fused voxel can depend on the tie-break.

The ties matter only for the SegMamba-alone label map, where the float32 winner was used. This is unchanged and is what
was scored.

## Files
- `baselines/b24_fusion_val_segmamba.py`: changed as above. The addendum 09 version had SHA-256 `d5b94765…43c2`.
- `slurm/b24_fusion_segmamba.sbatch` (new): reruns step 4 of `b24_stage2_segmamba.sbatch` only, after checking that
  steps 1–3 are complete.
- Hashes: `b24_addendum_11_hashes.json`.
