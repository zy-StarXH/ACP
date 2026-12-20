#!/bin/bash
# Source after scripts/setup_project_env.sh to isolate the project Conda prefix
# further from host libraries (host cuDNN 9.8 vs locked torch cuDNN 9.26).
if [[ -z "${ACP_PREFIX:-}" || ! -x "$ACP_PREFIX/bin/python" ]]; then
  echo "source scripts/setup_project_env.sh first" >&2
  return 1 2>/dev/null || exit 1
fi
_sp="$ACP_PREFIX/lib/python3.11/site-packages"
for _dir in "$_sp/nvidia/cudnn/lib" "$_sp/nvidia/nvshmem/lib" "$_sp/nvidia/nccl/lib" \
            "$_sp/nvidia/cusparselt/lib" "$_sp/nvidia/cu13/lib" "$_sp/torch/lib"; do
  [[ -d "$_dir" ]] || continue
  case ":${LD_LIBRARY_PATH:-}:" in
    *":$_dir:"*) ;;
    *) export LD_LIBRARY_PATH="$_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
  esac
done
export MUJOCO_GL="${MUJOCO_GL:-egl}"
unset _sp _dir
