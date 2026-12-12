# Does an Independent 3D ViT Help? Code and result files

This archive accompanies the BrainLes 2027 paper *"Does an Independent 3D ViT Help? Architecture Diversity,
Specialisation and Pretraining for Glioma Segmentation, Checked Against nnU-Net"*. With the BraTS 2023 adult glioma data,
it lets you rerun every experiment in the paper and regenerate every number and figure.

The archive contains code, environment lock files, case-ID splits, pre-declarations and the small result files the paper
is built from. It contains no MRI data, labels, predictions, probability maps or model weights.

## What the paper does

On a fixed patient-level split of BraTS 2023 GLI (792 / 204 / 255 scans), a plain 3D ViT is trained,
fused with an engineered CNN (B9*, B14, B16) and compared against nnU-Net and SegMamba trained on the same split. Three
pre-declared tests ask whether the ViT adds value over nnU-Net:
- probability fusion (B24);
- lesion-level false-positive verification (B1);
- scan-level failure detection (B28).

The test split was opened only by pre-declared, one-shot runs.

## Layout

| Path | Contents |
|---|---|
| `vit_specialists/` | ViT, fusion, baselines and paper code (`src/`, `experiments/`, `baselines/`, `b25/` = B1, `b26/`, `b28/`, `slurm/`, `tests/`, `paper/scripts/`) and `results/` (summary files only) |
| `b16_champion/` | The CNN code (B9*, B14, B16) imported by the ViT code (`src/`, `experiments/`, `tests/`, `docs/`) |
| `environment/` | Conda exports and pip lock files for every environment, plus third-party commit hashes |
| `splits/` | Train / validation / test case-ID lists and `split_metadata.json` with their SHA-256 |
| `predeclarations/INDEX.md` | Every pre-declaration, addendum and hash file, with its date and SHA-256 |
| `checkpoints.md` | Every checkpoint used, with size and SHA-256 |
| `LICENSE`, `THIRD_PARTY_NOTICES.md`, `CITATION.cff` | Licence (Apache-2.0), third-party notices, citation |

The two code folders must stay side by side: the ViT code finds the CNN code at `../b16_champion` (or at `$B16_ROOT`).

## Hardware used

- One NVIDIA H100 (80 GB) per training job.
- CPU-only nodes for scoring and statistics.
- Slurm job files are in `vit_specialists/slurm/`. Accounts, QOS names, partitions and home paths have been replaced with
  placeholders (`<ACCOUNT>`, `<QOS_GPU>`, `<QOS_CPU>`, `<PARTITION_GPU>`, `<PARTITION_CPU>`, `$HOME`).

## Data

The BraTS 2023 adult glioma (GLI) training data come from Synapse (syn51156910) under the BraTS data-use terms (CC BY-NC
4.0, non-commercial research only). No data are included here.

1. Accept the terms on Synapse and download `ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData`.
2. Unpack it so that each case is in `b16_champion/data/BraTS2023-GLI/<case-id>/`.
3. Put the split files where the code expects them:
   - `train.csv`, `val.csv` and `split_metadata.json` go in `b16_champion/data/splits/`;
   - `test.csv` goes in `vit_specialists/data/splits/`.

   The archive already places copies there; `splits/` holds the same files. The code checks the split files against the
   SHA-256 values in `split_metadata.json`; the test run refuses a `test.csv` whose SHA-256 differs.
4. MAE pretraining also uses the BraTS 2023 meningioma (MEN) and paediatric (PED) images without labels
   (`slurm/get_men_ped.sbatch`; it needs your own Synapse login).
5. The official-validation submissions (B26) use the 219-case GLI validation images (syn51514110); their scores come from
   the organisers' server.

Use the data under their terms, and cite the BraTS papers listed in the paper.

## Environments

There are four environments, all created with micromamba or conda:

| Environment | Used for | Files |
|---|---|---|
| `b16` | CNN, ViT, fusion, paper scripts | `environment/b16.conda.yml`, `environment/b16.pip.txt` |
| `nnunet` | nnU-Net v2 baseline and B1 | `environment/nnunet.conda.yml`, `environment/nnunet.pip.txt` |
| `segmamba` | SegMamba baseline | `environment/segmamba.conda.yml`, `environment/segmamba.pip.txt` |
| `bratsmetrics` | Official lesion-wise metric | `environment/bratsmetrics.conda.yml`, `environment/bratsmetrics.pip.txt` |

```bash
micromamba create -n b16 -f environment/b16.conda.yml        # likewise for nnunet, segmamba, bratsmetrics
```

Third-party code is not included. Clone it at the recorded commits (`environment/third_party_commits.txt`):

```bash
git clone https://github.com/ge-xing/SegMamba.git vit_specialists/baselines/segmamba/SegMamba
git -C vit_specialists/baselines/segmamba/SegMamba checkout cff35970e0c542ad940b5701267f1ac888298b06
git clone https://github.com/rachitsaluja/BraTS-2023-Metrics.git vit_specialists/baselines/BraTS-2023-Metrics
git -C vit_specialists/baselines/BraTS-2023-Metrics checkout 43c905242b2eecf421d4ab2da7af8ece9777d322
```

The CNN code also imports the baseline source tree of Valerio et al. (SegResNet, UNet and SwinUNETR training modules,
MIT licence), which is not redistributed here. Get it from the upstream repository at the commit we used and apply our
three-line change (DataLoader cache workers `None` → `1` in `modules/training.py`):

```bash
git clone https://github.com/albertovalerio/from-segmentation-to-explanation.git upstream
git -C upstream checkout 78f9bff7a83cfba9fb2cb83eb50e2bffddc1b936
cp -r upstream/src b16_champion/official_src
patch -p1 -d b16_champion/official_src < b16_champion/official_src.patch
```

`b16_champion/OFFICIAL_SRC_MANIFEST.md` lists the SHA-256 of every resulting file. The code finds the tree at
`b16_champion/official_src`, or at `$LETR_OFFICIAL_SRC`.

The paper figures were generated with Python 3.9 and the package versions in `environment/paper_figures.pip.txt`
(numpy, matplotlib). The figure scripts need only these packages.

Then set up the shell:

```bash
source vit_specialists/env.sh    # expects $HOME/vit_specialists and $HOME/b16_champion; edit the paths if yours differ
```

## One command per experiment

Each line submits the Slurm job used in the paper. The job files record the exact arguments; seeds and every other
choice are fixed in the code and in the pre-declarations.

| Experiment | Command (from `vit_specialists/slurm/`) |
|---|---|
| B9* (CNN) | `python b16_champion/experiments/run_b9_hpo.py` (final configuration recorded in `b16_champion/docs/`) |
| B14 (ET specialist) | `python b16_champion/experiments/train_b14_et_specialist.py` |
| B16 (CNN champion, inference only) | `python b16_champion/experiments/evaluate_b16_b9star_b14_ensemble.py` |
| Cache volumes | `python vit_specialists/experiments/cache_b21_volumes.py gli_train gli_val` |
| B21 MAE pretraining | `sbatch b21_mae.sbatch` (resumable) |
| B21 ViT base (no MAE / MAE init) | `sbatch b21_base.sbatch --no-mae` / `sbatch b21_base.sbatch` |
| B21 ViT specialists | `sbatch b21_spec.sbatch --region ET --base nomae` (likewise TC, WT) |
| B22 fusion (validation) | `sbatch b22_fusion.sbatch --base nomae` |
| B23 seeds 4, 5 and tiers (validation) | the `b21_*.sbatch` jobs with `--seed 4` / `--seed 5`, then `sbatch b23_tiers.sbatch` |
| B22 / B23 one-shot test | `sbatch b22_test.sbatch`, `sbatch b23_test.sbatch` (each refuses a second run) |
| B24 nnU-Net | `sbatch b24_nnunet_stage0.sbatch`, `sbatch b24_nnunet_train.sbatch`, `sbatch b24_stage2_nnunet.sbatch` |
| B24 SegMamba | `sbatch b24_segmamba_stage0.sbatch`, `sbatch b24_segmamba_train.sbatch`, `sbatch b24_stage2_segmamba.sbatch` |
| B24 fusion and rescoring | `sbatch b24_fusion_nnunet.sbatch`, `sbatch b24_fusion_segmamba.sbatch`, `sbatch b24_rescore_ours.sbatch` |
| B24 one-shot test | `PART=A sbatch b24_test.sbatch`, then `PART=B sbatch b24_test.sbatch` |
| B1 (lesion verification) | `sbatch b1_prep.sbatch`; `sbatch b1_train.sbatch <DATASET> <FOLD> <PLANS>`; `sbatch b1_folds_val.sbatch`; `sbatch b1_verifier_val.sbatch`; `sbatch b1_resencl_val.sbatch`; `PART=A` / `PART=B sbatch b1_test.sbatch` |
| B28 (failure detection) | `sbatch b28_failure_detection.sbatch` |
| B26 official validation | `sbatch b26_pipeline.sbatch` (writes the submission zips; you upload them yourself) |
| Training GPU-hours of the baselines | `python vit_specialists/baselines/b24_training_gpu_hours.py` |
| Fig. S3 inputs (validation scans only) | `sbatch fig7_infer.sbatch` |

**Regenerate every number and figure from the result files** (no GPU, no data):

```bash
cd vit_specialists/paper && python3 scripts/make_numbers.py && for f in scripts/fig_*.py; do python3 "$f"; done
```

This rewrites `paper/numbers.tex`, `paper/numbers_provenance.json` (each number's source file and SHA-256) and
`paper/tables/`, and every figure except the qualitative one (Fig. S3). That figure needs MRI slices, which are not
redistributed (`fig7_infer.py` recreates its input from the data).

## Runtimes and GPU-hours (one H100)

| Model | Training GPU-hours | Inference s/scan |
|---|---|---|
| ViT base (per seed) | 3.6 | 0.31 |
| B22 specialists, tier (c) (per seed) | 6.7 | 1.29 |
| MAE pretraining | 12.3 | — |
| nnU-Net (1000 epochs) | 3.8 | 0.47 |
| SegMamba (1000 epochs) | 26.9 | 4.09 |

Scoring, the B1 verifier and B28 run on CPU nodes in minutes to a few hours each.

## Reproducibility note: CPU thread count

MONAI's `NormalizeIntensity(nonzero=True, channel_wise=True)` runs as a CPU reduction. Its float32 result depends on
`torch.get_num_threads()`.

- Between 1 and 32 threads, individual normalized voxels differ by up to about 2×10⁻⁶.
- That moves 12–105 mask voxels per scan.
- Standard Dice changes by at most 2×10⁻⁴; per-scan lesion-wise Dice of single small lesions can change visibly.

Every result in the paper (validation and test) was computed with DataLoader workers (`num_workers` ≥ 1), and each worker
runs with 1 thread. To reproduce the stored values exactly, either keep `num_workers` ≥ 1 or call
`torch.set_num_threads(1)`. Normalising in float64 also removes the dependence, but then the results will not be
bit-identical to the published ones. Do not run with `num_workers=0` unless you also fix the thread count.

## Pre-declarations

Every pre-declaration and addendum is listed in `predeclarations/INDEX.md` with its date and SHA-256. The files stay at
their original paths under `vit_specialists/results/`, so the hashes recorded in them can be checked against the files.
B21 and B22 had no separate pre-declaration file: their fixed choices are recorded in the run reports and configs listed
in the index.

Slurm files and a few code files were changed only to remove cluster account names, hostnames and home paths
(`SANITIZATION.md`). Hashes recorded in a pre-declaration for those files therefore refer to the original versions.

## Licence

Code: Apache-2.0 (`LICENSE`). Third-party components and their licences: `THIRD_PARTY_NOTICES.md`. The BraTS data are not
covered by this licence.
