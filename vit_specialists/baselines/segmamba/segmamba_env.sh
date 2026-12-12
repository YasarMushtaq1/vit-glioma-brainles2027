# usage: source ~/vit_specialists/baselines/segmamba/segmamba_env.sh   (B24 SegMamba env; separate from b16)
eval "$(micromamba shell hook -s bash)"
micromamba activate segmamba
export B24=$HOME/vit_specialists/baselines
export SEGMAMBA_REPO=$B24/segmamba/SegMamba SEGMAMBA_WORK=$B24/segmamba/work
export PYTHONPATH=$SEGMAMBA_REPO
mkdir -p $SEGMAMBA_WORK && cd $SEGMAMBA_WORK   # the official scripts use paths relative to the working directory
export TRITON_CACHE_DIR=$HOME/.cache/triton_segmamba
