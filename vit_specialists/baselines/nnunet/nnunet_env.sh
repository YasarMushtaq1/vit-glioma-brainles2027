# usage: source ~/vit_specialists/baselines/nnunet/nnunet_env.sh   (B24 nnU-Net v2 env; separate from b16)
eval "$(micromamba shell hook -s bash)"
micromamba activate nnunet
export B24=$HOME/vit_specialists/baselines
export nnUNet_raw=$B24/nnunet/nnUNet_raw nnUNet_preprocessed=$B24/nnunet/nnUNet_preprocessed nnUNet_results=$B24/nnunet/nnUNet_results
export nnUNet_compile=${nnUNet_compile:-true}
export DATASET_ID=240 DATASET_NAME=Dataset240_BraTS23GLI_oursplit
# some GPU nodes mount /tmp noexec, which breaks torch.compile; keep compiler caches in home (as in vit_specialists/env.sh)
export TORCHINDUCTOR_CACHE_DIR=$HOME/.cache/torchinductor_nnunet TRITON_CACHE_DIR=$HOME/.cache/triton_nnunet
