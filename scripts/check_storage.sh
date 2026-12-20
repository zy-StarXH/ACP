#!/bin/bash
set -eo pipefail
cd /root/gpufree-data/ACP
source scripts/setup_project_env.sh
date --iso-8601=seconds
df -hT / .
findmnt -no TARGET,SOURCE,FSTYPE -T .
for path in InstinctMJ mjlab datasets/raw/* .conda/{acp,pkgs} .cache/* tmp artifacts/phase0 logs "$CONDA_PREFIX" "$(command -v python)" "$(command -v pip)" "$TMPDIR" "$PIP_CACHE_DIR" "$UV_CACHE_DIR" "$TORCH_HOME" "$HF_HOME" "$WARP_CACHE_PATH" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR"; do
    real=$(realpath -e "$path")
    [[ "$real" == "$PROJECT_ROOT"/* && "$(stat -c %d "$real")" == "$(stat -c %d .)" ]] || exit 1
    echo "$real"
done
du -sh .conda .cache datasets tmp InstinctMJ mjlab artifacts
echo "Storage locations verified"
