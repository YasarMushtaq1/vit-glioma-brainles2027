# B26 addendum 01 — inference and export pipeline, hashed before it runs on any official scan (2026-12-04)

This implements section 4 of the approved pre-declaration (`predeclaration.md`, sha `1160048f…`). Hashes are in
`addendum_01_hashes.json`.

| Step | Script | Env | What it does |
|---|---|---|---|
| 1 | `b26/b26_prepare.py` | b16 | Unzips syn51514110 (path-traversal guarded). Checks: 219 cases, each with exactly t1c/t1n/t2f/t2w and no segmentation; 240×240×155; no scan-ID overlap with our train/val/test lists. Patient-ID overlap is reported. Caches the images with our image-only pre-normalisation transform (`b21_cache.cache_case`, labelled=False). |
| 2 | `b26/b26_nnunet_official.py` | nnunet | nnU-Net primary (Dataset240 fold 0, `checkpoint_best`), with exactly B24's inference settings and probabilities saved. |
| 3 | `b26/b26_predict_ours.py` | b16 | B16, tiers (a)/(b)/(c) for seeds 3/4/5, and nnU-Net + ViT for seeds 3/4/5, as region masks in our space. Members are run exactly as in B23 and addenda 08/09. Per scan, nnU-Net's probabilities must decode to its own exported label map. CNN hashes are unchanged before and after. |
| 4 | `b26/b26_export.py` | b16 | `check-val`: the pre-declared export checks on our 204 validation scans, using the B24 rows (addenda 07–09) as references. `official`: exports, verifies, writes 14 zips, a manifest with SHA-256 per zip, and one checklist per submission. |

**Points of interpretation, fixed here.**
- **Label precedence:** ET (3) > TC (NCR, 1) > WT (ED, 2).
- **Read-back:** after export, the file read back through our label branch equals the nested masks (ET; TC ∪ ET;
  WT ∪ TC ∪ ET). The pre-declared tolerance for the resulting Dice change is ≤ 1e-4 in each region's mean, and ≤ 2e-3 per
  scan, against the row's recorded B24 values.
- **Reference geometry:** each scan's T1c image.
- **Inversion:** the orientation step is inverted, and the spacing step is asserted to be the identity (1 mm data).
- **Origin:** the official origin (0, −239, 0) is required, and must equal the input image's origin.

The zips are uploaded by the owner. Claude does not submit.

**Correction before any run (2026-12-04).** The `b16` environment has no SimpleITK. The format check in
`b26_export.py` now uses nibabel, with the same criteria: shape 240×240×155; affine equal to the input image's (so
direction, spacing and origin all match); ITK/LPS origin computed from the affine, (−a₀₃, −a₁₃, a₂₃) = (0, −239, 0);
labels in {0, 1, 2, 3}. The hashes were rewritten after this change, and no B26 step had run.
