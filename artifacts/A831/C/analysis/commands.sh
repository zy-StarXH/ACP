#!/usr/bin/env bash
set -euo pipefail
cd /root/gpufree-data/ACP
source scripts/setup_project_env.sh
export CUDA_VISIBLE_DEVICES=""
python3 artifacts/A831/C/analysis/selftest_a831.py
python3 artifacts/A831/C/analysis/analyze_a831.py --check-ready --out artifacts/A831/C/analysis
python3 artifacts/A831/C/analysis/analyze_a831.py --nodes A831_1000,A831_2000,A831_3000,H0_3000,H0_30000 --out artifacts/A831/C/analysis
