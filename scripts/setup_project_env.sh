#!/bin/bash
export PROJECT_ROOT=/root/gpufree-data/ACP
[[ $(findmnt -n -o TARGET -T "$PROJECT_ROOT") == /root/gpufree-data ]] || return 1
export ACP_PREFIX=$PROJECT_ROOT/.conda/acp CONDA_PKGS_DIRS=$PROJECT_ROOT/.conda/pkgs CONDA_ENVS_PATH=$PROJECT_ROOT/.conda
export TMPDIR=$PROJECT_ROOT/tmp TMP=$PROJECT_ROOT/tmp TEMP=$PROJECT_ROOT/tmp XDG_CACHE_HOME=$PROJECT_ROOT/.cache
for pair in PIP_CACHE_DIR:pip UV_CACHE_DIR:uv TORCH_HOME:torch TORCH_EXTENSIONS_DIR:torch_extensions HF_HOME:huggingface CUDA_CACHE_PATH:cuda TRITON_CACHE_DIR:triton MPLCONFIGDIR:matplotlib WANDB_DIR:wandb WANDB_CACHE_DIR:wandb_cache WARP_CACHE_PATH:warp UV_PYTHON_INSTALL_DIR:uv_python; do
  export "${pair%:*}=$XDG_CACHE_HOME/${pair#*:}"
  mkdir -p "$XDG_CACHE_HOME/${pair#*:}" || return 1
done
mkdir -p "$TMPDIR" "$CONDA_PKGS_DIRS" "$XDG_CACHE_HOME/downloads" || return 1
export PYTHONNOUSERSITE=1 WANDB_MODE=disabled UV_PROJECT_ENVIRONMENT=$ACP_PREFIX
if [[ -x "$ACP_PREFIX/bin/python" ]]; then
  source /opt/conda/etc/profile.d/conda.sh && conda activate "$ACP_PREFIX" || return 1
fi

if [[ -x "$ACP_PREFIX/bin/python" && -f "$PROJECT_ROOT/scripts/env_activate.sh" ]]; then
  source "$PROJECT_ROOT/scripts/env_activate.sh" || return 1
fi
