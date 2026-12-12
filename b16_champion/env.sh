# usage: source ~/b16_champion/env.sh   -> activates the b16 Python env, sets project vars, cd into project
export MAMBA_ROOT_PREFIX=${MAMBA_ROOT_PREFIX:-$HOME/micromamba}
eval "$(micromamba shell hook -s bash)"
micromamba activate b16
export B16_ROOT=$HOME/b16_champion
export LETR_OFFICIAL_SRC=${LETR_OFFICIAL_SRC:-$B16_ROOT/official_src}   # third-party tree, not included
export BRATS2023_DATA_ROOT=$B16_ROOT/data/BraTS2023-GLI
export PYTHONPATH=$B16_ROOT${PYTHONPATH:+:$PYTHONPATH}
cd "$B16_ROOT"
