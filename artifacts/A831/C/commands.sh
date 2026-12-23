#!/usr/bin/env bash
set -euo pipefail
cd /root/gpufree-data/ACP
source scripts/setup_project_env.sh
export CUDA_VISIBLE_DEVICES=""
python3 artifacts/A831/C/recompute_831.py
