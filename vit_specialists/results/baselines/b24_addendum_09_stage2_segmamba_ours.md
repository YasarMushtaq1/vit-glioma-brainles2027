# B24 addendum 09 — Stage 2 code for SegMamba, SegMamba + ViT fusion, and rescoring of our models; hashed before any of it runs (2026-12-04)

Owner's instruction (2026-12-04): "write addendum 09 for SegMamba as planned". Validation only (the 204 scans of
`baselines/splits/val_ids.txt`). No test scan is read, and every Python step runs under the quota guard (addendum 05).
Addenda 07 and 08 are reused unchanged where noted. Hashes are in `b24_addendum_09_hashes.json`.

## SegMamba Stage 2 (`slurm/b24_stage2_segmamba.sbatch`; it starts only after training job 60457 has finished)

**`baselines/segmamba/b24_segmamba_stage2.py` (new).**
- It imports the Stage 0 script `b24_segmamba_predict.py` unchanged: model, official Predictor, sliding window
  128³ / overlap 0.5 / Gaussian, mirroring on 3 axes unless `--no-mirror`, `predict_raw_probability`, argmax over the 4
  labels, the official un-crop, saved with the scan's geometry.
- It accepts validation IDs only.
- **Recorded deviation (infrastructure only).** The official `predict_noncrop_probability` writes into a `uint8` array.
  That is correct for labels, but it would set probabilities to 0. So, with `--save-probabilities`, the 4-label softmax
  of the same mirrored, resampled logits is placed into the original grid with the same bounding box in a float array,
  with background = 1 outside the crop.
- Check on every scan: the argmax of the saved probabilities equals the saved label map exactly.

**`baselines/segmamba/b24_segmamba_order.py` (new).**
- Candidates, as pre-declared: `b24_ckpt_ep0050` … `ep1000`, plus the official `best_model_*.pt`. `final_model`
  (= ep1000) is counted once.
- best_model's saved epoch is read from the training log.
- The selection itself is the unchanged `baselines/b24_select.py` (addendum 07): best mean of ET/TC/WT standard Dice,
  no mirroring; a tie goes to the later-saved checkpoint.

**Rows, scored with the unchanged `b24_score_val.py --labels brats`:**

| Row | Checkpoint | Inference |
|---|---|---|
| `segmamba_primary` | `best_model` | mirroring; probabilities saved for fusion |
| `segmamba_notta` | `best_model` | no mirroring |
| `segmamba_final` | `final_model` | mirroring |
| `segmamba_selected` | the selected checkpoint | mirroring; recorded as identical to primary if the selection is `best_model` |

The official lesion-wise metric is computed on every row (`b24_lesionwise.py`, unchanged).

## SegMamba + ViT base fusion (`baselines/b24_fusion_val_segmamba.py`, new; run inside the same job)
- The pre-declared rule: ½ SegMamba primary + ½ ViT base per region, threshold 0.5, ViT seeds 3, 4 and 5.
- SegMamba regions are formed from its softmax: ET = p(3), TC = p(1) + p(3), WT = p(1) + p(2) + p(3).
- They are moved into our space with the label branch's spatial steps, the same way as nnU-Net in addendum 08.
- It imports addendum 08's scorer, constants and ViT loading unchanged.

**Checks (abort on the first failure):**
1. Truth hash.
2. The argmax of the saved probabilities, moved the same way, gives exactly the `segmamba_primary` scored masks.
3. The ViT base alone reproduces its recorded per-scan Dice (2e-3) and recorded B23 tier (a) Dice (1e-4).

Then the lesion-wise metric per seed row, and `b24_fusion_summary.py --baseline segmamba` (addendum 08, unchanged).

## Rescoring of our frozen models (`baselines/b24_rescore_ours.py`, new; `slurm/b24_rescore_ours.sbatch`)

**Rows:**
- `ours_b16`: ET = ½ B9* + ½ B14 ≥ 0.5; TC and WT = B9* ≥ 0.5.
- `ours_tier_{a,b,c}_seed{3,4,5}`: built with B23's `tier_masks`, imported unchanged.

Members are loaded and run exactly as in B23. The scorer is the same as for the baselines (Dice and HD95 from packed
masks), followed by the official lesion-wise metric.

**Reproduction checks, pre-declared (abort on failure):**
- Standard Dice within 2e-3 per scan and 1e-4 overall, compared with:
  - B23 validation `per_case_metrics.csv` and `summary.json`, for the tiers;
  - B16's recorded per-scan ET and the B22 table's "B16 (champion)" values, for B16.
- The ground-truth hash.
- CNN checkpoint hashes unchanged.

This adds a new metric to frozen models; no model is changed.

## Not in this addendum
- The B24 one-shot test (its own lock and pre-declared run).
- B25/B1, which has its own pre-declaration.
- B26, which is awaiting approval.
