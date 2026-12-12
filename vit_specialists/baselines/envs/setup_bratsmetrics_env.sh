#!/bin/bash
# B24: env for the official BraTS 2023 lesion-wise metrics (rachitsaluja/BraTS-2023-Metrics @ 43c90524), pinned to its requirements.txt.
set -euo pipefail
eval "$(micromamba shell hook -s bash)"
micromamba env list | grep -q "^ *bratsmetrics " || micromamba create -y -n bratsmetrics -c conda-forge python=3.10
micromamba activate bratsmetrics
pip install --no-cache-dir -r $HOME/vit_specialists/baselines/BraTS-2023-Metrics/requirements.txt
pip freeze
