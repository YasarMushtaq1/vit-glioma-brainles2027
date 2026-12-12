# B23 — seed replicates and cost tiers (one-shot test)

Held-out GLI test split, 255 scans, evaluated once as pre-declared (config.json). Mean ± sample std across seeds 3, 4, 5. Seed 3 tiers (a) and (c) come from the existing b22_test run. Nothing is selected from these results.

| Tier | ET | TC | WT | Mean |
|---|---:|---:|---:|---:|
| (a) ViT base alone | 0.8780 ± 0.0013 | 0.9125 ± 0.0011 | 0.9206 ± 0.0038 | 0.9037 ± 0.0018 |
| (b) B9* + ViT base | 0.8797 ± 0.0008 | 0.9153 ± 0.0015 | 0.9249 ± 0.0014 | 0.9066 ± 0.0006 |
| (c) B22 | 0.8796 ± 0.0008 | 0.9154 ± 0.0018 | 0.9270 ± 0.0003 | 0.9073 ± 0.0003 |
| B16 (reference, no seeds) | 0.8753 | 0.9080 | 0.9150 | 0.8994 |

## Per seed

| Tier | Seed | ET | TC | WT | Mean | Source |
|---|---:|---:|---:|---:|---:|---|
| (a) ViT base alone | 3 | 0.8784 | 0.9115 | 0.9226 | 0.9042 | b22_test |
| (a) ViT base alone | 4 | 0.8765 | 0.9124 | 0.9162 | 0.9017 | this run |
| (a) ViT base alone | 5 | 0.8791 | 0.9137 | 0.9229 | 0.9052 | this run |
| (b) B9* + ViT base | 3 | 0.8801 | 0.9136 | 0.9261 | 0.9066 | this run |
| (b) B9* + ViT base | 4 | 0.8787 | 0.9160 | 0.9234 | 0.9060 | this run |
| (b) B9* + ViT base | 5 | 0.8802 | 0.9164 | 0.9252 | 0.9073 | this run |
| (c) B22 | 3 | 0.8804 | 0.9134 | 0.9272 | 0.9070 | b22_test |
| (c) B22 | 4 | 0.8798 | 0.9158 | 0.9267 | 0.9075 | this run |
| (c) B22 | 5 | 0.8788 | 0.9168 | 0.9272 | 0.9076 | this run |

Checks: pipeline check on 8 validation scans matched the recorded B23 per-case Dice (max |diff| 0.00000); B16 recomputed here vs b22_test: max |diff| 0.0e+00 (PASS, tolerance 0.0001); checkpoint SHA-256 unchanged before and after.
