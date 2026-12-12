# B26 — official BraTS 2023 GLI validation submissions: pre-declaration (DRAFT for the owner's approval, 2026-12-04)

Status: **DRAFT, not hashed, nothing downloaded or submitted.** On approval, the file is renamed `predeclaration.md` and
hashed before any validation scan is downloaded.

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

**Schedule** (UTC days; if a day is missed, everything shifts in this order, and slot 7 keeps its window):

| Days | Submissions |
|---|---|
| D1 | slots 1 and 2 (seed 3) |
| D2 | slot 2 (seeds 4, 5) |
| D3 | slot 3; slot 4 (seed 3) |
| D4 | slot 4 (seeds 4, 5) |
| D5 | slot 5 (seeds 3, 4) |
| D6 | slot 5 (seed 5); slot 6 (seed 3) |
| D7 | slot 6 (seeds 4, 5) |
| 2026-12-26 to 2026-12-31 | slot 7 (B1). Its window is never used for slots 1–6. |

**If time runs short:** seeds 4 and 5 of slots 4–6 are dropped first, in reverse order (slot 6, then 5, then 4).
Seed 3 is the pre-declared primary seed of B22.

**Alternative for the owner to choose:** seed 3 only for slots 2, 4, 5 and 6 (7 submissions, 4 days). In that case no
seed spread is reported for the official numbers.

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

## 6. Owner actions required (see the chat message for exact steps)
1. Accept the data terms.
2. Certify the Synapse account.
3. Create a token and store it on the HPC only.
4. Create a private Synapse project.
5. Approve this file.
6. Choose who uploads: the owner, by hand, or a script with the stored token.
