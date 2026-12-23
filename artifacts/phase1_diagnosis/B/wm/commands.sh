#!/usr/bin/env bash
set -euo pipefail
cd /root/gpufree-data/ACP
source scripts/setup_project_env.sh
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=8
W=artifacts/phase1_diagnosis/B/wm
python -u "$W/scripts/verify_setup.py" 2>&1 | tee "$W/verify_setup.log"
python -u "$W/scripts/run_openloop.py" 2>&1 | tee "$W/run_openloop.log"
python -u "$W/scripts/align_rewards.py" 2>&1 | tee "$W/align_rewards.log"
python -u "$W/scripts/rollout_rewards.py" 2>&1 | tee "$W/rollout_rewards.log"
