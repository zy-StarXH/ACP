#!/bin/bash
# Source after scripts/setup_project_env.sh to isolate the project Conda prefix
# further from host libraries (host cuDNN 9.8 vs locked torch cuDNN 9.26).
if [[ -z "${ACP_PREFIX:-}" || ! -x "$ACP_PREFIX/bin/python" ]]; then
  echo "source scripts/setup_project_env.sh first" >&2
  return 1 2>/dev/null || exit 1
fi
_sp="$ACP_PREFIX/lib/python3.11/site-packages"
_libs=""
for _name in cudnn nvshmem nccl cusparselt cu13; do
  if [[ -d "$_sp/nvidia/$_name/lib" ]]; then
    _libs="${_libs:+$_libs:}$_sp/nvidia/$_name/lib"
  fi
done
if [[ -n "$_libs" && ":${LD_LIBRARY_PATH:-}:" != *":$_libs:"* ]]; then
  export LD_LIBRARY_PATH="$_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export MUJOCO_GL="${MUJOCO_GL:-egl}"
unset _sp _libs _name
