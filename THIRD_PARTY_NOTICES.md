# Third-party notices

The code in this archive is released under Apache-2.0 (`LICENSE`). It depends on the following third-party software,
none of which is redistributed here. Install each from its source at the version in `environment/`; each remains under
its own licence.

| Component | Used for | Version / commit | Licence | Included? |
|---|---|---|---|---|
| nnU-Net v2 (DKFZ) | nnU-Net and ResEnc L baselines, B1 fold models | `nnunetv2` 2.8.1 (`environment/nnunet.pip.txt`) | Apache-2.0 | No (pip) |
| SegMamba (ge-xing/SegMamba) | SegMamba baseline | commit in `environment/third_party_commits.txt` | No licence file in the repository at that commit; check with the authors before redistributing | No (clone) |
| BraTS-2023-Metrics (rachitsaluja/BraTS-2023-Metrics) | Official lesion-wise Dice and HD95 | commit in `environment/third_party_commits.txt` | No licence file in the repository at that commit; check with the authors before redistributing | No (clone) |
| MONAI | Transforms, sliding-window inference, networks | `monai` in `environment/*.pip.txt` | Apache-2.0 | No (pip) |
| PyTorch | Deep-learning framework | `torch` in `environment/*.pip.txt` | BSD-3-Clause | No (pip) |
| from-segmentation-to-explanation (Valerio et al., albertovalerio/from-segmentation-to-explanation) | SegResNet / UNet / SwinUNETR training modules imported by the CNN code (`official_src`) | commit in `README.md`; our 3-line change in `b16_champion/official_src.patch` | MIT | No (clone + patch) |

All other Python dependencies are listed with exact versions in `environment/` and keep their own licences.

The BraTS 2023 data are not part of this archive and are not covered by its licence. They are available from Synapse
(syn51156910) under CC BY-NC 4.0 for non-commercial research. Cite the BraTS papers listed in the paper's data
statement.
