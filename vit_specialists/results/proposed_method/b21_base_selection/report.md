# STOP 2 — B21 base with vs without MAE, and the base-selection rule

Rule (declared before either base finished): Specialists (and therefore B22) use the stage-2 base with the higher validation mean Dice (ET, TC, WT); a tie goes to the MAE base. Decided only once both bases have finished.

| Model | ET | TC | WT | Mean | Best epoch | GPU-h | r(ET) | r(TC) | r(WT) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B9* | 0.8955 | 0.9216 | 0.9218 | 0.9129 | | | | | |
| ViT base, MAE init | 0.8953 | 0.9266 | 0.9226 | 0.9148 | 126 | 3.60 | 0.937 | 0.760 | 0.659 |
| ViT base, no MAE (ablation) ✓ | 0.8936 | 0.9263 | 0.9258 | 0.9152 | 148 | 4.04 | 0.942 | 0.767 | 0.693 |

r = Pearson correlation of per-scan Dice with B9* (non-empty references). MAE pretraining: 400 epochs, 12.28 GPU-h. MAE init changes mean Dice by -0.04 points.

**Selected base: ViT base, no MAE (ablation).** Specialists and B22 from the other base are kept for comparison only.

## Specialists

| Base | Region | Dice | Base, same channel | B9* | Status |
|---|---|---:|---:|---:|---|
| nomae | ET | 0.8970 | 0.8936 | 0.8955 | selected |
| nomae | TC | 0.9290 | 0.9263 | 0.9216 | selected |
| nomae | WT | 0.9266 | 0.9258 | 0.9218 | selected |

All three specialists exist for the selected base.

## B22

- nomae base: ET 0.9017, TC 0.9289, WT 0.9301, mean 0.9203; rule met: True; of record.
