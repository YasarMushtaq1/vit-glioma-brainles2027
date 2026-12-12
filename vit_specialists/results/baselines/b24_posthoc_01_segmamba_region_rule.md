# B24 post-hoc diagnostic 01: SegMamba alone under the fusion's region rule

**Status: post-hoc diagnostic, not pre-declared.** Requested by the owner on 2026-12-05, after the addendum 11 fusion
rerun was submitted and before any fusion result was seen. It changes no pre-declared row, result, selection or check;
its outputs are new files with the prefix `posthoc_`. It is reported only as a diagnostic, next to the pre-declared rows.

## Question
The scored SegMamba row (`segmamba_primary`) takes the argmax over SegMamba's 4 labels. The SegMamba + ViT fusion instead
thresholds region probabilities (ET = p3, TC = p1 + p3, WT = p1 + p2 + p3), so part of any fusion gain could come from the
change of decision rule rather than from the ViT. This diagnostic scores SegMamba alone under the fusion's rule.

## Row
`posthoc_segmamba_region_rule`: per region, SegMamba primary region probability ≥ 0.5, no ViT. The region probabilities
are the fusion's SegMamba member, unchanged. Ground truth comes from the `segmamba_primary` mask files, with the truth hash
checked, and the same geometry check (addendum 11). Scored with the same scorer and the same official lesion-wise metric.
Also recorded: per region, voxels where this rule and the scored argmax masks disagree.

## Existing controls
None does this for SegMamba. For nnU-Net the question does not arise: its scored row already thresholds region
probabilities at 0.5 (region-based training, sigmoid outputs).

## Files
- `baselines/b24_posthoc_segmamba_regions.py`
- `baselines/b24_posthoc_segmamba_compare.py`
- `slurm/b24_posthoc_segmamba_regions.sbatch` (runs after job 60781)
- Outputs: `results/baselines/b24_val/posthoc_segmamba_region_rule/`, `posthoc_segmamba_compare.{json,md}`
- Hashes: `b24_posthoc_01_hashes.json`
