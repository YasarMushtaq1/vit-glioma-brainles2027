# usage: source ~/vit_specialists/env.sh
# Reuses the b16 Python env and reads ~/b16_champion (code, splits, data, checkpoints) without changing it.
source "$HOME/b16_champion/env.sh"
export VIT_ROOT=$HOME/vit_specialists
export PYTHONPATH=$VIT_ROOT
# some GPU nodes mount /tmp noexec, which breaks torch.compile; keep compiler caches in home
export TORCHINDUCTOR_CACHE_DIR=$HOME/.cache/torchinductor
export TRITON_CACHE_DIR=$HOME/.cache/triton
cd "$VIT_ROOT"
