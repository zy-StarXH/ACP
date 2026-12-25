#!/usr/bin/env bash
set -euo pipefail
cd /root/gpufree-data/ACP
source scripts/setup_project_env.sh
export CUDA_VISIBLE_DEVICES=""
python3 artifacts/A831/C/analysis/selftest_a831.py
python3 artifacts/A831/C/analysis/analyze_a831.py --check-ready --out artifacts/A831/C/analysis
# After B eval nodes are complete:
# python3 artifacts/A831/C/analysis/analyze_a831.py --out artifacts/A831/C/analysis
