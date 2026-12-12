#!/bin/bash
# B24: separate micromamba env for SegMamba (official repo ge-xing/SegMamba @ cff35970).
# torch 2.0.1 + CUDA 11.8 toolchain (the era of the repo's bundled causal-conv1d 1.0.0 / mamba_ssm 1.0.1; sm_90 needs >= 11.8).
# Every pip install runs under a constraint file pinning torch 2.0.1 / torchvision 0.15.2, so nothing can upgrade torch
# after the CUDA kernels are compiled against it (first attempt failed that way). Kernels are compiled last.
set -euo pipefail
eval "$(micromamba shell hook -s bash)"
ENV=segmamba
REPO=$HOME/vit_specialists/baselines/segmamba/SegMamba
micromamba env remove -y -n $ENV >/dev/null 2>&1 || true
micromamba create -y -n $ENV -c conda-forge python=3.10
micromamba install -y -n $ENV -c "nvidia/label/cuda-11.8.0" cuda-toolkit
micromamba activate $ENV
CONSTRAINTS=$(mktemp); printf 'torch==2.0.1+cu118\ntorchvision==0.15.2+cu118\nnumpy<2\nsetuptools<70\n' > $CONSTRAINTS
PIP="pip install --no-cache-dir -c $CONSTRAINTS --extra-index-url https://download.pytorch.org/whl/cu118"
$PIP torch torchvision
$PIP numpy packaging ninja einops "triton==2.0.0" "transformers<4.40" setuptools wheel
$PIP "monai==1.3.0" SimpleITK batchgenerators "acvl_utils<0.3" "dynamic_network_architectures<0.4" \
     medpy scikit-image scikit-learn pandas tensorboardX tensorboard nibabel tqdm "connected-components-3d"
export CUDA_HOME=$CONDA_PREFIX TORCH_CUDA_ARCH_LIST="9.0" MAX_JOBS=${SLURM_CPUS_PER_TASK:-16}
nvcc --version
rm -rf $REPO/causal-conv1d/build $REPO/mamba/build
cd $REPO/causal-conv1d && CAUSAL_CONV1D_FORCE_BUILD=TRUE python setup.py install
cd $REPO/mamba && MAMBA_FORCE_BUILD=TRUE python setup.py install
cd $REPO && python -c "import torch, mamba_ssm, causal_conv1d; assert torch.__version__.startswith('2.0.1'); print('torch', torch.__version__, 'mamba_ssm', mamba_ssm.__version__, 'causal_conv1d', causal_conv1d.__version__)"
pip freeze
