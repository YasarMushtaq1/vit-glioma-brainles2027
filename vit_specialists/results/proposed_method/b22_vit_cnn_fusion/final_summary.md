# 3D ViT specialists fused with the CNN champion — final summary

Validation set (204 scans; Dice averaged over scans with a non-empty reference, ET over 199). Test scans accessed: 0.
Numbering (per instruction): B21 = all transformer training (MAE, base, specialists); B22 = ViT + CNN fusion.

## 1. Results

| Model | ET | TC | WT | Mean |
|---|---:|---:|---:|---:|
| B9* | 0.8955 | 0.9216 | 0.9218 | 0.9129 |
| B14 | 0.8967 | 0.9216 | 0.9218 | 0.9133 |
| B16 (previous champion) | 0.8993 | 0.9216 | 0.9218 | 0.9142 |
| B21 ViT base, MAE init | 0.8953 | 0.9266 | 0.9226 | 0.9148 |
| B21 ViT base, no MAE (selected) | 0.8936 | 0.9263 | 0.9258 | 0.9152 |
| B21 ViT-ET specialist | 0.8970 | | | |
| B21 ViT-TC specialist | | 0.9290 | | |
| B21 ViT-WT specialist | | | 0.9266 | |
| **B22 (fixed-weight fusion)** | **0.9017** | **0.9289** | **0.9301** | **0.9203** |

B22: ET = 1/3 B9* + 1/3 B14 + 1/3 ViT-ET; TC, WT = 1/2 B9* + 1/2 ViT specialist; threshold 0.5; nothing tuned.

**B22 is adopted as the new champion.** Pre-declared rule: ET 0.9017 > 0.8993, TC 0.9289 ≥ 0.9216, WT 0.9301 ≥ 0.9218 — all met.
The specialists' base was chosen by the pre-declared rule (higher base mean Dice): no-MAE 0.9152 vs MAE 0.9148.

Per-scan vs B16 (ET): 173 wins / 4 ties / 26 losses. Weak spots: hardest 25% of scans 0.7037 vs B16 0.7050; small ET loses 14 of 59.

## 2. Cost

| | B16 | B22 |
|---|---:|---:|
| Parameters | 10.03 M | 94.83 M |
| Inference per scan (1 × H100) | 0.37 s | 1.29 s |
| Peak inference memory | 9.4 GiB | 9.4 GiB |
| Training compute of new components | 0 | 7.07 GPU-h |

B22 components: no-MAE base 4.04, ET 1.00, TC 1.04, WT 0.99 GPU-h. Spent but not used by B22: MAE pretraining 12.28 GPU-h, MAE base 3.60 GPU-h.
All jobs in the project, including benchmark, caching, diagnostics and evaluation: about 24 GPU-h.

## 3. New files (all in ~/vit_specialists; nothing in b16_champion changed)

- `env.sh`
- `src/__init__.py`, `src/proposed/__init__.py` — path extensions reusing b16_champion code read-only
- `src/proposed/b21_vit3d.py` — ViT-S/8 3D, UNETR-style decoder, MAE, weight loading
- `src/proposed/b21_cache.py` — lossless volume cache
- `src/proposed/cnn_members.py` — read-only B9*/B14 loading with SHA-256 checks
- `src/proposed/vit_seg_training.py` — shared training, validation and checkpointing
- `experiments/__init__.py`, `benchmark_b21_vit3d.py`, `cache_b21_volumes.py`, `train_b21_mae.py`, `train_b21_vit_base.py`,
  `train_b21_vit_specialist.py`, `select_b21_base.py`, `diagnose_b21_fusion.py`, `evaluate_b22_vit_cnn_fusion.py`
- `tests/test_b21_vit3d.py` (13 tests), `tests/test_b21_cache.py` (3 tests); the existing 28 B16 tests still pass
- `slurm/stage0_benchmark.sbatch`, `cache.sbatch`, `cache_external.sbatch`, `get_men_ped.sbatch`, `b21_mae.sbatch`,
  `b21_base.sbatch`, `b21_spec.sbatch`, `b21_diag.sbatch`, `b22_fusion.sbatch`
- Results: `results/proposed_method/{b21_vit3d, b21_mae, b21_vit_base, b21_vit_base_nomae, b21_vit_spec_{et,tc,wt}_nomae,
  b21_base_selection, b9star_reference, b22_vit_cnn_fusion}/`; checkpoints under `checkpoints/proposed_method/`

## 4. Deviations from the brief

1. **Numbering:** B21–B22 instead of B21–B24 (your instruction). Brief B21 → B21 stage 1, B22 → B21 stage 2, B23 → B21 stage 3, B24 → B22.
2. **Directory:** `~/vit_specialists`, separate from `~/b16_champion` (your instruction). b16_champion code is imported read-only.
3. **MAE data:** MET and SSA are no longer on the BraTS 2023 Synapse pages. Pretraining used GLI train + MEN + PED (2,077 scans, case list hashed); no GLI validation or test patient.
4. **Segmentation loss:** Dice only, not Dice + BCE. The brief says to match `official_src`, and the baseline uses DiceLoss only.
5. **Decoder bottleneck:** a 1×1 fuse instead of a 3³ residual block, to stay under 30 M parameters (28.27 M; 35.3 M otherwise).
6. **B9\* loading:** the bundle lacks the B1/B7/baseline checkpoints the B16 evaluator chains through. The bare architecture is loaded strictly from the B9* checkpoint instead. Every recorded score reproduces within 1e-5.
7. **Data path:** a lossless cache of the baseline-transformed volumes instead of on-the-fly loading. Same transforms; B9* reproduces to 3e-6.
8. **Stage 0:** benchmarked through sbatch, not an interactive `gpu.sh` session.
9. **Specialists:** trained one at a time; only one GPU was free while MAE ran. The no-MAE specialists were trained before STOP 2, marked provisional (your instruction), and the rule later selected them.
10. **Base-selection tie-break** (tie → MAE base) added before the MAE base finished; it was not needed.
11. **Diagnostic fusion preview** on validation with the no-MAE base before B22 (your request). B22's weights were fixed by the brief beforehand, so the preview chose nothing.
12. **Per-scan member check:** tolerance 2e-3 instead of 1e-3. Measured loader/fp16 noise reaches 0.00127, so 1e-3 would abort a correct run. The overall 1e-4 check is kept.

## 5. Not done

- **Test set:** never opened, per hard rule 1. Running it needs your explicit decision.
- **Version control:** nothing committed or pushed.
