# B26 — official BraTS 2023 GLI validation submissions: pre-declaration (approved 2026-12-04)

Status: **approved by the owner on 2026-12-04** ("all 15 submissions, seed-3 rows first, B1 slot 26–31 Dec; I'll upload
manually"). Hashed before any validation scan is downloaded. Nothing has been submitted.

## 1. Purpose
An external, organiser-scored evaluation of frozen models on the 219 hidden-label BraTS 2023 adult glioma (GLI)
validation scans. It is not affected by our earlier test-split runs. It feeds:
- the B24 / B23 paper ("does an independent ViT help, checked against nnU-Net?");
- B25 / B1 (one reserved slot).

## 2. Venue and constraints (read from the Synapse REST API on 2026-12-04)
- **Queue:** 9615339, "BraTS 2023: Segmentation - Adult Glioma".
  - Continuous-evaluation round from 2025-07-08 to **2027-01-01 07:59 UTC**.
  - 2 submissions per day; the counter resets at 00:00 UTC; invalid submissions do not count.
- **Data:** `ASNR-MICCAI-BraTS2023-GLI-Challenge-ValidationData.zip` (syn51514110), 219 cases, images only. It is used
  only for inference; no label exists locally.
- **Scoring:** by the organisers. They report mean lesion-wise Dice and HD95 for ET, TC and WT, and the number of cases
  evaluated.
- **Submission format:** one `.nii.gz` per case, 240×240×155, origin [0, −239, 0], filename ending `-{5-digit ID}-{3-digit
  timepoint}.nii.gz`, labels 1 = NCR, 2 = ED, 3 = ET. All files go in one `.zip`, submitted from the owner's Synapse
  project.
- **Privacy:** the continuous-evaluation leaderboard is public and shows the submitter's Synapse name or team.

## 3. Rows and order
Every model is frozen exactly as recorded, with no re-training, no new selection, no post-processing and no TTA beyond
each model's recorded inference. Each submission is one complete prediction set for one row and one seed.

| Slot | Row | Seeds | Submissions | Model (frozen) |
|---|---|---|---|---|
| 1 | nnU-Net primary | — | 1 | B24 Dataset240 fold 0, `checkpoint_best`, nnU-Net default inference (mirroring) |
| 2 | Tier (b): ½ B9* + ½ ViT base | 3, 4, 5 | 3 | B23 tier (b) |
| 3 | B16 | — | 1 | B9* (TC, WT) and ½ B9* + ½ B14 (ET), as recorded |
| 4 | Tier (a): ViT base alone | 3, 4, 5 | 3 | B23 tier (a) |
| 5 | Tier (c): B22 | 3, 4, 5 | 3 | B22 / B23 tier (c) |
| 6 | nnU-Net + ViT base | 3, 4, 5 | 3 | B24 addendum 08 rule: ½ nnU-Net primary + ½ ViT base per region, threshold 0.5 |
| 7 | **Reserved: B1 primary (R4)** | — | 1 | frozen per the B25/B1 pre-declaration §8, by 2026-12-25 |

**Total:** 15 submissions; at 2 per day that is 8 days.

**Schedule (owner's approved order: seed-3 rows first).** Submission order, two per UTC day. Days are counted from the
first submission. If a day is missed, the order is kept. Slot 7 (B1) uses only the 26–31 December window, and that window
is never used for submissions 1–14.

| # | Row | Seed |
|---|---|---|
| 1 | nnU-Net primary | — |
| 2 | Tier (b) | 3 |
| 3 | B16 | — |
| 4 | Tier (a) | 3 |
| 5 | Tier (c) | 3 |
| 6 | nnU-Net + ViT | 3 |
| 7 | Tier (b) | 4 |
| 8 | Tier (b) | 5 |
| 9 | Tier (a) | 4 |
| 10 | Tier (a) | 5 |
| 11 | Tier (c) | 4 |
| 12 | Tier (c) | 5 |
| 13 | nnU-Net + ViT | 4 |
| 14 | nnU-Net + ViT | 5 |
| 15 | B1 primary (R4) | — (26–31 Dec) |

If time runs short before 26 December, submissions 14, 13, 12 and so on are dropped from the end of the list.

**Upload.** The owner uploads and submits each zip by hand. Claude prepares each zip, verifies it, and gives a per-submission
checklist (zip name, SHA-256, file count, row, seed, the date slot, and the fields to record afterwards).

## 4. Export pipeline (fixed; checked before any submission)
- **Our models** predict in our evaluator space (MONAI Orientation RAS, 1 mm).
  1. Region masks are converted to labels with the precedence ET (3) > TC (1, NCR) > WT (2, ED), i.e. label = 2 on WT,
     1 on TC, 3 on ET, each overwriting the previous.
  2. They are moved back to the original image grid by inverting the orientation transform.
  3. They are saved with the original T1 image's header.
- **nnU-Net rows:** nnU-Net's own export, converted to BraTS labels (ED 1 → 2, NCR 2 → 1, ET 3 → 3), with the header
  copied from the input image.
- **Input preprocessing for our models:** identical to our validation pipeline (the image branch of
  `_shared_before_normalization`, then `NormalizeIntensity(nonzero, channel-wise)`), using the existing unlabelled path
  of `src/proposed/b21_cache.cache_case`.

**Checks, all on our own 204 validation scans and run before the first download:**
1. **Round trip.** For every row, the exported files read back through our label branch must equal the row's region
   masks exactly, except voxels that are not nested (e.g. ET outside TC). Their count and effect on Dice is reported per
   row, and the mean-Dice change must be ≤ 1e-4.
2. **Format.** Every file is 240×240×155, has origin [0, −239, 0], uses labels in {0, 1, 2, 3} and is named correctly.
3. **Reproduction.** The validation scores of each exported row reproduce its recorded validation Dice: 1e-4 overall,
   2e-3 per scan.

The same checks (format, 219 files, case IDs) run on each official prediction set before it is zipped.

## 5. What is reported
- The organiser-returned lesion-wise Dice and HD95 per region, the mean, and the number of cases, per submission.
- For seeds, the mean ± sample std.
- Nothing is selected from these results, and no model is changed after seeing them.
- The organiser returns no per-case values, so there are no significance tests on this set.
- Every submission, including invalid ones, is logged with its date, the zip's SHA-256 and the Synapse submission ID.

## 6. Owner actions (approved 2026-12-04)
1. Accept the data terms.
2. Certify the Synapse account.
3. Create a token and store it on the HPC only.
4. Create a private Synapse project.
5. Approve this file.
6. Choose who uploads: the owner, by hand, or a script with the stored token.
