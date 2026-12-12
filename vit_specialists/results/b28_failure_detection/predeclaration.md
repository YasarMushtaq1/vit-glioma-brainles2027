# B28 — scan-level failure detection by cross-architecture disagreement: pre-declaration (2026-12-06)

Written and hashed **before any B28 code is run and before any B28 score is computed**. This file is not edited after
hashing; any change goes into a dated, separately hashed addendum (`addendum_NN_*.md`) that states whether it was made
before or after seeing results.

Owner's request (2026-12-06): "New B28 (validation only, CPU): scan-level failure detection, pre-declared before any
result. Compare as detectors of scans with low Dice (per region): (1) pairwise Dice among the 5 nnU-Net folds (Zenk et
al. 2025 baseline), (2) nnU-Net vs ViT pairwise Dice (seeds 3/4/5), (3) both combined. Evaluate with risk-coverage curves
(AURC) and AUROC, patient-grouped bootstrap CIs. Claim: (2) beats (1)."

## 1. Question
For the deployed nnU-Net (the B24 primary row), **does disagreement with an independently trained architecture (the ViT)
flag scans with low Dice better than disagreement among nnU-Net's own 5 cross-validation folds**, the strong, simple
baseline of Zenk et al. (2025, failure detection benchmark for medical image segmentation)?

## 2. What is already known (stated honestly)
- The per-scan Dice of the nnU-Net primary row on validation is known (B24, `results/baselines/b24_val/nnunet_primary`).
- The 5 Dataset250 fold masks (B1, `results/b25_b1/folds_val`) and the ViT seed masks (B25 cache) exist and were used by
  B1 for **component-level** features (fold and seed overlap counts per component).
- **No scan-level agreement score (pairwise Dice between any two of these masks) has been computed or looked at.**
- B1's validation results (component-level verification) are known; B28 asks a different, scan-level question.

## 3. Data (fixed)
- **Validation split only: 204 scans, 182 patients.** No training scan is scored; **no test scan is read.**
- Inputs, all already in our evaluator space, read only:
  - `results/b25_diagnosis/cache/<case>.npz`: ground truth, nnU-Net primary region masks (`nnunet`), ViT base masks
    (`vit_s3`, `vit_s4`, `vit_s5`; frozen no-MAE ViT base, B21/B23).
  - `results/b25_b1/folds_val/<case>.npz`: the 5 Dataset250 fold masks (`mask_f0`…`mask_f4`; ET/TC/WT region masks from
    nnU-Net's own region decoding, the same decoding as the deployed model; each checked against that fold's exported
    label map in B1). These models were trained on the 792 training scans only; validation is external to all 5 folds.
- Regions: ET, TC, WT, each analysed separately.
- CPU only.

## 4. Target: the deployed model's quality
- **Deployed model:** nnU-Net primary (Dataset240, fold 0 = our split, `checkpoint_best`, mirroring; B24 primary row; B1
  R0).
- **Risk per scan and region:** r = 1 − Dice(nnU-Net primary, ground truth), standard Dice in our voxel space, computed
  from the cache masks and checked against the B24 per-scan values (1e-6; the run aborts otherwise).
- **Scans included per region:** those with a non-empty reference, the same as every B24 standard-Dice mean. The counts
  are reported.
- **Failure label (for AUROC):** Dice < 0.80 (primary). Dice < 0.90 is reported as a secondary threshold. If a region has
  fewer than 10 failures at 0.80, its AUROC is reported but flagged as unstable.

## 5. Detectors (confidence scores; higher = more confident the scan is fine)
Pairwise Dice between two binary masks A, B of one region: 2|A∩B| / (|A| + |B|), and **1 when both are empty**.

| # | Detector | Score per scan and region |
|---|---|---|
| **D1** (baseline) | Within-architecture: pairwise Dice among the 5 nnU-Net folds (Zenk et al. 2025) | mean over the 10 fold pairs |
| **D2** | Cross-architecture: nnU-Net primary vs ViT | mean over seeds 3, 4, 5 of Dice(nnU-Net primary, ViT seed s) |
| **D3** | Both combined | (D1 + D2) / 2, a fixed average with no fitted weights |
| D1b (secondary, no claim) | Deployed model vs its own folds | mean over the 5 folds of Dice(nnU-Net primary, fold k) |

D1b is the within-architecture analogue of D2 (the deployed mask compared with other models). It separates "compared
with the deployed mask" from "compared with a different architecture". It is reported descriptively and is not part of
any claim.

No detector has a tuned parameter. No other detector is added after seeing results.

## 6. Metrics
- **AURC (primary):** area under the risk-coverage curve. Scans are sorted by confidence, most confident first; at
  coverage k/n the selective risk is the mean risk of the k most confident scans; AURC = mean of these n values (Geifman
  et al.). **Lower is better.** Ties in confidence are handled by giving every tied scan the mean risk of its tie group,
  which equals the expected AURC over random orderings of the tie.
- Reported with AURC: the random-ranking value (mean risk), the optimal value (sorting by the true risk) and E-AURC =
  AURC − optimal.
- **AUROC (secondary):** failure (Dice < 0.80; and < 0.90) vs non-failure, with the detector's negative score as the
  failure score (Mann–Whitney, ties count ½).
- Secondary target, descriptive only: the same AURC with risk = 1 − official lesion-wise Dice of nnU-Net primary
  (`results/baselines/b24_val/nnunet_primary/lesionwise.csv`, all 204 scans).
- Risk-coverage curves for D1, D2, D3 (and D1b) per region are plotted.

## 7. Uncertainty and the claim
- **Patient-grouped bootstrap:** resample the 182 patients with replacement, taking all scans of each drawn patient;
  10,000 resamples; NumPy `default_rng(28)`; percentile 95% CIs. The same resamples are used for every metric and
  difference (paired).
- **Primary claim: D2 beats D1.** Per region, Δ = AURC(D2) − AURC(D1).
  - Two-sided bootstrap p-value: p = min(1, 2·min(#(Δ* ≥ 0) + 1, #(Δ* ≤ 0) + 1) / (10,000 + 1)).
  - Holm correction over the 3 regions.
  - The claim holds for a region if Δ < 0 and the Holm-adjusted p < 0.05.
  - The result is reported per region, as "supported in k of 3 regions". There is no pooled claim.
- Secondary, descriptive only (CIs, no tests): AURC(D3) − AURC(D1), AURC(D3) − AURC(D2), AURC(D1b) − AURC(D1), and the
  AUROC differences.

## 8. Things decided now to avoid forking paths
- No detector, threshold, region, target or aggregation is added or changed after seeing results except in an addendum
  that says so.
- The nnU-Net primary row, the fold masks and the ViT masks are used exactly as stored; nothing is retrained.
- The code is hashed before it is run (`code_hashes.json`). Outputs: `results/b28_failure_detection/` (`per_scan.csv`
  with every score and risk, `b28_results.json`, `b28_results.md`, risk-coverage figure).
- **Cost:** D1 needs the 5 extra fold models (B1 already paid: training GPU-hours and ~0.48 s/scan × 5 inference); D2
  needs the 3 ViT seeds. Both are reported.
