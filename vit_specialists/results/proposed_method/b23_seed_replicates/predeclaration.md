# B23 — seed replicates and cost tiers (pre-declared before any training)

Declared by the project owner on 2026-12-02, after B22 was adopted and scored once on test, and before any B23 training.
Script hashes at declaration time: `predeclaration_hashes.json`.

## Training
- Retrain the no-MAE ViT base and its ET, TC, WT specialists with seeds 4 and 5, exactly the B21 recipe.
  Seed 3 is the existing B21 run. No change to settings or to the CNN members (B9*, B14).
- The only code change is a `--seed` option. Seed 3 configs are verified identical to the recorded ones.
  Runs: `b23_vit_base_nomae_seed{4,5}`, `b23_vit_spec_{et,tc,wt}_nomae_seed{4,5}`. Each specialist starts from its own seed's base.

## Fixed tiers (threshold 0.5 on averaged sigmoid probabilities)
| Tier | ET | TC | WT |
|---|---|---|---|
| (a) ViT base alone | base | base | base |
| (b) B9* + ViT base | ½ B9* + ½ base | ½ B9* + ½ base | ½ B9* + ½ base |
| (c) B22 | ⅓ B9* + ⅓ B14 + ⅓ ViT-ET | ½ B9* + ½ ViT-TC | ½ B9* + ½ ViT-WT |

## Validation
Each tier for seeds 3, 4, 5. Report per-seed scores and the mean ± std over the 3 seeds (sample std, ddof = 1),
for ET, TC, WT and their mean. Report params, s/scan and training GPU-hours per tier.
Metric as before: DiceMetric(include_background=True, reduction="mean_batch"), empty references ignored.

## Test (one run, after the validation report and the owner's go-ahead)
All three tiers for seeds 4 and 5, plus tier (b) for seed 3. Seed 3 tiers (a) and (c) come from the existing
one-shot `b22_test` run and are not re-scored. Same safeguards as `b22_test`. Report mean ± std across seeds.
Nothing is selected from the test results.
