# One-shot test evaluation: B16, B22 and the ViT base

Held-out GLI test split, 255 scans, evaluated once with rows, weights and metric declared beforehand (config.json). No model, weight or threshold changes after this run.

| Model | ET | TC | WT | Mean |
|---|---:|---:|---:|---:|
| B16 | 0.8753 | 0.9080 | 0.9150 | 0.8994 |
| B22 | 0.8804 | 0.9134 | 0.9272 | 0.9070 |
| ViT base (no MAE) (secondary) | 0.8784 | 0.9115 | 0.9226 | 0.9042 |
| B22 − B16 (points) | +0.51 | +0.54 | +1.22 | +0.76 |

Scans with a non-empty reference: ET 251, TC 254, WT 255.

Per-scan B22 vs B16 (B22 wins / ties / B16 wins): ET 214 / 1 / 36; TC 220 / 0 / 34; WT 218 / 0 / 37.

Pipeline check: 8 validation scans through the identical test pipeline matched their recorded per-case Dice (max |diff| 0.00000). Checkpoint SHA-256 unchanged before and after.
