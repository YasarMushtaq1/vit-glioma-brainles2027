# B25 / B1 — cross-architecture lesion-level verification: pre-declaration (2026-12-04)

Written and hashed **before any B1 code is built or any B1 model is trained**. Owner's decision (2026-12-04): proceed
with B1, framed as "cross-architecture lesion-level verification". Baselines: the published BraTS 2023 size thresholds;
nnU-Net 5-fold uncertainty (approved: train the folds on the 792 training scans only); and ResEnc L as a stronger base.
Target: rules frozen by about 2026-12-25, for one official BraTS 2023 validation submission (the B1 slot reserved in
B26).

This file is not edited after hashing. Changes go into dated, separately hashed addenda (`addendum_NN_*.md`).

## 1. Question
nnU-Net's lesion-wise Dice is limited mostly by a few, mostly tiny, confident false-positive components (B25 Part A).
**Does verifying each predicted lesion with an independently trained architecture (the ViT) remove false positives
better than within-architecture evidence (nnU-Net's own 5-fold ensemble) or published size rules, without losing true
lesions?** Decisions are made by a rule derived from the lesion-wise metric itself, not by tuned cut-offs.

## 2. Data and what each part may be used for
- **Training split (792 scans):**
  - nnU-Net 5-fold models (new; §3.2) and the ResEnc L base (§3.3) are trained here.
  - No B1 decision parameter is fit here.
- **Validation split (204 scans):**
  - The verifier (§4) and the expected-lesion-Dice table (§5) are fit here.
  - The validation numbers are reported out-of-fold: 5-fold cross-validation over scans, folds = sorted case IDs, scan
    i → fold i mod 5, the same as `b25/b25_feasibility.py`.
  - The frozen rule is then refit on all 204 scans.
- **Official BraTS 2023 GLI validation (219 hidden-label scans; Synapse queue 9615339):**
  - The primary evaluation.
  - One submission for the B1 primary row, in the slot reserved in B26; nothing is selected from its result.
- **Our 255-scan test split:**
  - Already opened by B22, B23 and (pending) B24.
  - Secondary only: one pre-declared run of all §6 rows, after the official submission, reported as "previously opened
    set".

## 3. Bases and members (fixed)
1. **nnU-Net primary:** the B24 primary row (Dataset240, fold 0 = our split, `checkpoint_best`, mirroring). This is the
   base of the B1 primary row.
2. **nnU-Net 5-fold models:**
   - A new dataset ID (Dataset250), containing only the 792 training scans.
   - Plans are made by `nnUNetv2_plan_and_preprocess` on those 792 scans alone.
   - 5 folds, grouped by patient (5-digit BraTS subject ID) and assigned deterministically; split file hashed before
     training.
   - Official recipe: 3d_fullres, region-based, 1000 epochs; final checkpoint of each fold; inference with mirroring.
   - The models never see a validation or test scan.
   - Used (a) as within-architecture uncertainty features and (b) as a base, "5-fold ensemble" = mean of the 5 fold
     probability maps.
3. **ResEnc L base:**
   - nnU-Net residual-encoder preset L (Isensee et al., MICCAI 2024; `nnUNetPlannerResEncL`).
   - New dataset ID (Dataset251) with the same 996 cases and the same fold 0 (our split) as Dataset240, so it is
     directly comparable to the B24 primary row.
   - 1000 epochs, `checkpoint_best`, mirroring.
4. **ViT base (cross-architecture verifier):** the frozen no-MAE ViT base, seeds 3, 4 and 5 (B21/B23), used unchanged.
   It is never retrained in B1.

Dataset250 and Dataset251 are new folders. Dataset240 and every other B16–B24 file are not modified.

## 4. The verifier (fixed now)
- **Unit:** each 26-connected component of each region (ET, TC, WT) of the base prediction.
- **Label for fitting:** "false positive" = the component matches no ground-truth lesion under the official BraTS 2023
  GLI lesion matching (verified re-implementation in `b25/b25_analyze.py`).
- **Eligibility:** every ET component is eligible, so a whole-scan "no ET" decision is possible. For TC and WT, the
  largest component of the scan is never removed.

**Features**, by group (the groups define the ablations):

| Group | Features |
|---|---|
| S (size / context) | log(1+volume); rank by volume within the scan and region; distance (mm) from the component's centroid to the largest component of the same region; whether the component lies inside the base's WT mask (ET, TC only) |
| N (base confidence) | mean and max base probability over the component |
| F (within-architecture: 5-fold nnU-Net) | mean over the component of the 5-fold mean probability; number of folds (0–5) whose thresholded mask overlaps the component; mean voxel-wise std of the 5 fold probabilities |
| V (cross-architecture: ViT) | mean over the component of the 3-seed mean ViT probability; fraction of the component covered by the ViT seed-majority mask; number of ViT seeds (0–3) overlapping the component |

**Model:**
- L2-regularised logistic regression with standardised features and balanced class weights, one model per region.
- C is chosen from {0.01, 0.1, 1, 10} by inner cross-validation on log-loss.
- **Output:** q = estimated probability that the component is a false positive.
- Logistic regression is fixed as the only model family. No other learner is tried and then selected.

## 5. The decision rule (fixed now; derived from the lesion-wise metric)
For one scan and region, with kept component set K:
- d̂_j = expected lesion Dice of component j if it is a true positive. It is the validation mean lesion Dice of true
  positives in j's size bin (<50, 50–200, 200–1000, >1000 voxels), per region.
- m̂ = the expected number of missed counted lesions per scan: the validation mean of the base's misses, per region.

The expected lesion-wise Dice of a kept set is approximately

  E[LW](K) = Σ_{j∈K} (1−q_j) d̂_j  /  ( Σ_{j∈K} q_j + Σ_{j∈all} (1−q_j)·[vol_j > 50] + m̂ ).

- A false-positive component adds 1 to the denominator.
- A true lesion stays in the denominator whether or not it is kept.
- So removing j changes the numerator by −(1−q_j)d̂_j and the denominator by −q_j.

**Rule:**
1. Greedily remove the component with the smallest ratio (1−q_j)d̂_j / q_j while that ratio is below the current E[LW].
   Removal then raises E[LW]; when no ratio is below it, stop.
2. Then compare with removing everything: E[LW](∅) = Π_j q_j (the scan has no lesion of that region, so lesion-wise
   Dice = 1) for ET. For TC and WT the largest component stays.
3. Keep whichever of the two is higher.

There is no tuned threshold. Region masks after removal are thresholded and exported exactly like the base.

## 6. Rows (all pre-declared now; validation numbers out-of-fold)

| # | Row | Base | Verifier features | Decision |
|---|---|---|---|---|
| R0 | nnU-Net primary | nnU-Net primary | — | — |
| R1 | Published size thresholds | nnU-Net primary | — | remove components < WT 250 / TC 150 / ET 100 voxels (Ferreira et al. 2024), largest kept |
| R2 | 5-fold uncertainty filter | nnU-Net primary | — | remove components overlapped by fewer than 3 of 5 folds, largest kept for TC/WT |
| R3 | 5-fold ensemble | mean of 5 folds | — | — |
| **R4 (B1 primary)** | **Cross-architecture verification** | **nnU-Net primary** | **S+N+F+V** | **§5 rule** |
| R5 | Within-architecture verification (ablation) | nnU-Net primary | S+N+F | §5 rule |
| R6 | ViT-only verification (ablation) | nnU-Net primary | S+N+V | §5 rule |
| R7 | Fixed-threshold decision (ablation) | nnU-Net primary | S+N+F+V | remove if q > 0.5 |
| R8 | ResEnc L | ResEnc L | — | — |
| R9 | ResEnc L + B1 | ResEnc L | S+N+F+V (refit on ResEnc L components) | §5 rule |

**Primary claims and how each is tested (validation out-of-fold; official validation for R4 vs. R0):**
1. R4 > R1 on mean lesion-wise Dice (ET, TC, WT). This is the claim to beat published practice.
2. R4 > R5, which isolates the cross-architecture contribution.
3. R4 does not lower standard Dice: every region within −0.002 of R0.
4. R9 vs. R8: does the gain survive a stronger base?

Validation-only rows: R2 and R3 use thresholds and parameters fixed above, so nothing is tuned on any evaluation set.

## 7. Metrics and tests
Same evaluator as B24:
- standard Dice and HD95 in our voxel space;
- the official BraTS 2023 lesion-wise Dice and HD95 (BraTS-GLI settings).

Paired per-scan Wilcoxon signed-rank tests on lesion-wise Dice, for claims 1, 2 and 4 per region (9 tests), with Holm
correction within that family. Raw and adjusted p-values are reported, with direction. The official validation returns
only means, so its result is reported descriptively.

## 8. Freeze and timeline
- **By 2026-12-25:** the verifier code, the d̂/m̂ tables, the frozen logistic models (fit on all 204 validation scans)
  and the export pipeline are hashed in an addendum. That addendum is written before inference on the official
  validation scans.
- **2026-12-26 to 2026-12-31:** the official submission of R4, one slot in B26.
- **If the rules are not frozen by 2026-12-30,** the slot is not used, and that is reported.

## 9. Things decided now to avoid forking paths
- No feature, model family, size bin or decision rule is added after looking at validation results. Any change goes in an
  addendum that states it was made after seeing results.
- If a fold of Dataset250 or ResEnc L fails, it is resumed, not re-designed.
- **Cost reporting:**
  - extra training GPU-hours (5 folds; ResEnc L);
  - extra inference time per scan (5 folds + 3 ViT seeds);
  - verifier fitting time.
