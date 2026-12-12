# Sanitization

Copies in this archive differ from the originals only where listed: cluster home paths, user names, Slurm accounts, QOS and partition names and hostnames were replaced by placeholders. Numbers are unaffected. `paper/numbers_provenance.json` regenerated from this archive therefore records the released SHA-256 of these files instead of the original one.

| File | Replacements | SHA-256 original | SHA-256 released |
|---|---|---|---|
| `b16_champion/env.sh` | environment prefix ×1 | `a937873c2919a830…` | `a51a2e6d1f6b13a2…` |
| `b16_champion/experiments/run_official_segmentation.py` | local path ×1 | `5702f613374235cf…` | `38f58f0878b5eb68…` |
| `b16_champion/src/__init__.py` | local path ×1 | `d92e79a6cbdb6116…` | `263f58ec64597636…` |
| `b16_champion/src/proposed/letr_seg.py` | local path ×1 | `e79ca347274e5db4…` | `de97656357b9a243…` |
| `vit_specialists/baselines/b24_quota_guard.sh` | home file system ×2 | `46b8e509693abc21…` | `30f00278fcbf020d…` |
| `vit_specialists/results/b25_b1/addendum_07_segmamba_npy_manifest.json` | home path ×1 | `c757f072b3d6879d…` | `647f276a9de3ccc8…` |
| `vit_specialists/results/baselines/b24_addendum_04_quota.md` | home file system ×1 | `6464e688817c76fb…` | `8fa4b30ad919859f…` |
| `vit_specialists/results/baselines/b24_val/nnunet_final/summary.json` | home path ×1 | `e5ccefe5f2362618…` | `1bcae6009692dbdc…` |
| `vit_specialists/results/baselines/b24_val/nnunet_notta/summary.json` | home path ×1 | `6ddf86a896156a19…` | `842f5d62a8465c2e…` |
| `vit_specialists/results/baselines/b24_val/nnunet_primary/summary.json` | home path ×1 | `42281fa43909aac6…` | `196e4abf9477aa13…` |
| `vit_specialists/results/baselines/b24_val/segmamba_primary/summary.json` | home path ×1 | `857a3bfbdb6469e7…` | `657027a513174b2d…` |
| `vit_specialists/results/baselines/b24_val/segmamba_primary/timing.json` | home path ×1 | `a7e1e02c06a7b7a1…` | `20848ef52e32c6ff…` |
| `vit_specialists/results/proposed_method/b21_mae/run_001/summary.json` | home path ×1 | `c777d14c26fe179b…` | `c28e16259771107c…` |
| `vit_specialists/results/proposed_method/b22_test/run_001/config.json` | home path ×2 | `75af461b5b2616ac…` | `ec13a735bd860eab…` |
| `vit_specialists/results/proposed_method/b23_seed_replicates/test/config.json` | home path ×2 | `b5c6695b256e6d25…` | `bd8a0d12267fb3f0…` |
| `vit_specialists/slurm/b1_folds_val.sbatch` | Slurm account ×1, QOS name ×1, partition ×1 | `f77b83d9ddccea0a…` | `f42620e5414f663e…` |
| `vit_specialists/slurm/b1_prep.sbatch` | Slurm account ×1, QOS name ×1, partition ×1 | `b28a1c56cfe3e1d8…` | `3bc835f1b5585cfa…` |
| `vit_specialists/slurm/b1_resencl_val.sbatch` | Slurm account ×1, QOS name ×1, partition ×1 | `c3baeb9da028cbbd…` | `e5b93597d9a1d3d5…` |
| `vit_specialists/slurm/b1_test.sbatch` | Slurm account ×1, QOS name ×1, partition ×1 | `0c20037729ef2478…` | `9751db636c9e2ee1…` |
| `vit_specialists/slurm/b1_train.sbatch` | Slurm account ×1, QOS name ×1, partition ×1 | `bbba100734f4b03e…` | `1cfade14079d285d…` |
| `vit_specialists/slurm/b1_verifier_val.sbatch` | Slurm account ×1, QOS name ×1, partition ×1 | `b3eac4d0a022ef1f…` | `919f0eac9e31b6fa…` |
| `vit_specialists/slurm/b21_base.sbatch` | Slurm account ×1, QOS name ×1, partition ×1 | `cbcbd402b684e594…` | `d7fc9734521d2c3f…` |
| `vit_specialists/slurm/b21_diag.sbatch` | Slurm account ×1, QOS name ×1, partition ×1 | `1560b15eb071d098…` | `a9c3b0524e85ed22…` |
| `vit_specialists/slurm/b21_mae.sbatch` | Slurm account ×1, QOS name ×1, partition ×1 | `65976a4fb16301af…` | `7a2c30688e828103…` |
| `vit_specialists/slurm/b21_spec.sbatch` | Slurm account ×1, QOS name ×1, partition ×1 | `529c4d12506f0d6c…` | `4487ef4fdb6423e8…` |
| `vit_specialists/slurm/b22_fusion.sbatch` | Slurm account ×1, QOS name ×1, partition ×1 | `2fe674617ac69e30…` | `668ca4ee5f4a9311…` |
| `vit_specialists/slurm/b22_test.sbatch` | Slurm account ×1, QOS name ×1, partition ×1 | `b38bb29d4f73e896…` | `f2f65d86cf8b4b92…` |
| `vit_specialists/slurm/b23_test.sbatch` | Slurm account ×1, QOS name ×1, partition ×1 | `57514937932fc6a3…` | `41663e2dbf89197b…` |
| `vit_specialists/slurm/b23_tiers.sbatch` | Slurm account ×1, QOS name ×1, partition ×1 | `d3850bd6b1d59f5d…` | `b6837fb62e281c11…` |
| `vit_specialists/slurm/b24_fusion_nnunet.sbatch` | Slurm account ×1, QOS name ×1, partition ×1 | `4d1bed70889039d2…` | `c7fbed6b8bc03a2f…` |
| `vit_specialists/slurm/b24_fusion_segmamba.sbatch` | Slurm account ×1, QOS name ×1, partition ×1 | `0ed7c354d4caeac7…` | `388f34a3642de7b3…` |
| `vit_specialists/slurm/b24_nnunet_stage0.sbatch` | Slurm account ×1, QOS name ×1, partition ×1 | `18d54857b79db009…` | `7656a9ff34145fc1…` |
| `vit_specialists/slurm/b24_nnunet_train.sbatch` | Slurm account ×1, QOS name ×1, partition ×1 | `e009b519f74e4e5a…` | `31f7d9fb546bfc6b…` |
| `vit_specialists/slurm/b24_posthoc_segmamba_regions.sbatch` | Slurm account ×1, QOS name ×1, partition ×1 | `a4a78527821fbfc1…` | `cb9dc1e3d6845bf3…` |
| `vit_specialists/slurm/b24_rescore_ours.sbatch` | Slurm account ×1, QOS name ×1, partition ×1 | `c5b106ae651ebfd4…` | `edd85352a6870626…` |
| `vit_specialists/slurm/b24_segmamba_stage0.sbatch` | Slurm account ×1, QOS name ×1, partition ×1 | `03e3662ccbe4406e…` | `5706d47c2da7fe9d…` |
| `vit_specialists/slurm/b24_segmamba_train.sbatch` | Slurm account ×1, QOS name ×1, partition ×1 | `6750a1877d97be5b…` | `0f7d8a57a70920eb…` |
| `vit_specialists/slurm/b24_stage2_nnunet.sbatch` | Slurm account ×1, QOS name ×1, partition ×1 | `50b681662db338e2…` | `cf686a67d1120eaa…` |
| `vit_specialists/slurm/b24_stage2_segmamba.sbatch` | Slurm account ×1, QOS name ×1, partition ×1 | `2fb6a0c4cc407a2a…` | `ace0c0d5c076a244…` |
| `vit_specialists/slurm/b24_test.sbatch` | Slurm account ×1, QOS name ×1, partition ×1 | `b0158ba8bab6e4a7…` | `dce8d11054cc0ee0…` |
| `vit_specialists/slurm/b25_analyze.sbatch` | Slurm account ×1, QOS name ×1, partition ×1 | `46b7ade4cf60d658…` | `389aa3403da48a56…` |
| `vit_specialists/slurm/b25_collect.sbatch` | Slurm account ×1, QOS name ×1, partition ×1 | `9ea15d7ffef9b811…` | `2358b91da609927c…` |
| `vit_specialists/slurm/b25_feasibility.sbatch` | Slurm account ×1, QOS name ×1, partition ×1 | `7fecdef6e4905d1a…` | `d4aa7ca85a344114…` |
| `vit_specialists/slurm/b26_nesting.sbatch` | Slurm account ×1, QOS name ×1, partition ×1 | `5b3ac010d6349c7c…` | `16be7a65ca8a8570…` |
| `vit_specialists/slurm/b26_pipeline.sbatch` | Slurm account ×1, QOS name ×1, partition ×1 | `f1e282714ec1de25…` | `5fcb7f98823fca9c…` |
| `vit_specialists/slurm/b28_failure_detection.sbatch` | Slurm account ×1, QOS name ×1, partition ×1 | `63ff6acdc8d54ca1…` | `a0506e50adfa07a0…` |
| `vit_specialists/slurm/cache_external.sbatch` | Slurm account ×1, QOS name ×1, partition ×1 | `ee6af6321fa8c9c7…` | `5a1ab4177722a265…` |
| `vit_specialists/slurm/fig7_infer.sbatch` | Slurm account ×1, QOS name ×1, partition ×1 | `9209f1e266b15e19…` | `fa2c32de51bba24c…` |
| `vit_specialists/slurm/get_men_ped.sbatch` | partition ×1 | `556a71bb5e94efca…` | `bc9535097563deb5…` |
| `vit_specialists/slurm/stage0_benchmark.sbatch` | Slurm account ×1, QOS name ×1, partition ×1 | `6f0483eafb86e23b…` | `12f62448fadf5f1d…` |
