# B26 addendum 03 — label-map nesting: ET > NCR > ED painting for every row (owner's decision, 2026-12-04)

## What happened
The pre-declared export check (section 4) stopped job 60650 at tier (b) seed 3, scan BraTS-GLI-00002-000. After the
label round trip, TC Dice was 0.9121, against the recorded 0.9091; the tolerance is 2e-3 per scan.
- **Cause.** Our fused rows threshold ET, TC and WT separately, so a voxel can be ET without being TC, or TC without
  being WT. A BraTS label map (NCR 1, ED 2, ET 3) cannot represent such voxels.
- **Not affected.** nnU-Net's export paints nested labels by construction, so its row passed exactly. No zip was made and
  nothing was submitted.

## Decision (owner, 2026-12-04)
> "Use extension (ET > NCR > ED painting, as nnU-Net does) for every row."

- **Painting:** label 2 on WT, then 1 on TC, then 3 on ET. The submitted label map therefore encodes ET; TC ∪ ET;
  WT ∪ TC ∪ ET. This is exactly the export as written in addendum 01.
- **What is submitted:** for every row except nnU-Net primary, the submitted row is the nested (extended) version of the
  recorded row. Official results are reported as such, and the paper says so.

## Effect on our 204 validation scans
Read-only diagnostic: `b26/b26_nesting_diagnostic.py`, output `nesting_diagnostic.json`, Slurm job 60704. Dice is
standard Dice over scans with a non-empty reference.

**How to read the table:**
- **Non-nested voxels:** voxels relabelled by the round trip.
- **Change:** extended Dice minus recorded (un-nested) Dice.
- **ET never changes,** because extension only adds ET voxels to TC and WT.

| Row | Non-nested voxels | Scans affected (of 204) | Mean Dice change ET / TC / WT | Largest single-scan change ET / TC / WT | Scans with \|change\| > 2e-3 (ET / TC / WT) |
|---|---|---|---|---|---|
| nnU-Net primary | 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| B16 | 81,705 | 198 | +0.00000 / +0.00226 / +0.00034 | +0.0000 / +0.0389 / +0.0083 | 0 / 73 / 10 |
| Tier (a) seed 3 | 18,447 | 196 | +0.00000 / -0.00000 / +0.00003 | +0.0000 / -0.0034 / -0.0041 | 0 / 12 / 3 |
| Tier (a) seed 4 | 24,324 | 200 | +0.00000 / -0.00012 / +0.00005 | +0.0000 / -0.0104 / +0.0135 | 0 / 5 / 6 |
| Tier (a) seed 5 | 18,700 | 197 | +0.00000 / -0.00000 / +0.00003 | +0.0000 / +0.0033 / -0.0022 | 0 / 5 / 1 |
| Tier (b) seed 3 | 27,817 | 194 | +0.00000 / +0.00039 / +0.00009 | +0.0000 / +0.0207 / +0.0026 | 0 / 22 / 2 |
| Tier (b) seed 4 | 30,835 | 198 | +0.00000 / +0.00052 / +0.00010 | +0.0000 / +0.0224 / +0.0068 | 0 / 26 / 3 |
| Tier (b) seed 5 | 28,046 | 196 | +0.00000 / +0.00046 / +0.00007 | +0.0000 / +0.0186 / +0.0042 | 0 / 20 / 1 |
| Tier (c) seed 3 | 132,301 | 195 | +0.00000 / +0.00125 / +0.00201 | +0.0000 / +0.0563 / +0.2264 | 0 / 39 / 15 |
| Tier (c) seed 4 | 139,293 | 200 | +0.00000 / +0.00073 / +0.00201 | +0.0000 / +0.0606 / +0.2393 | 0 / 41 / 13 |
| Tier (c) seed 5 | 116,671 | 202 | +0.00000 / +0.00207 / +0.00123 | +0.0000 / +0.0941 / +0.1290 | 0 / 75 / 9 |
| nnU-Net + ViT seed 3 | 11,827 | 191 | +0.00000 / +0.00002 / +0.00003 | +0.0000 / +0.0056 / +0.0025 | 0 / 4 / 1 |
| nnU-Net + ViT seed 4 | 10,966 | 187 | +0.00000 / -0.00001 / +0.00002 | +0.0000 / +0.0068 / +0.0007 | 0 / 2 / 0 |
| nnU-Net + ViT seed 5 | 11,844 | 191 | +0.00000 / +0.00002 / +0.00002 | +0.0000 / +0.0074 / -0.0022 | 0 / 2 / 2 |

**Summary.** The changes are small and mostly positive. The largest mean changes are tier (c) WT (+0.0020) and B16 TC
(+0.0023). Single scans can move a lot: tier (c) WT reaches +0.24 on one scan, where the WT specialist missed core voxels
that the ET/TC members found. The nnU-Net + ViT and tier (a) rows change by at most 1.2e-4 in any region mean.

## Check changed accordingly (`b26/b26_export.py check-val`)
- **Unchanged:** the exported file, read back through our label branch, must equal the extended masks exactly.
- **New reference:** the per-scan Dice of the read-back must reproduce the **extended** masks' Dice within 1e-6. This
  replaces the comparison with the un-nested recorded Dice (2e-3 per scan, 1e-4 per mean).
- **Still reported:** the change against the recorded un-nested values, per row (in `export_check_val.json`).
- The format checks are unchanged.

The B26 job then resumes from the export step. Inference (nnU-Net official, our rows) is finished and is not rerun.
