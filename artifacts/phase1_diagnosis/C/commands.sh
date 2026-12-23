#!/usr/bin/env bash
# CPU only. Does not train, evaluate, or modify original scores.
set -euo pipefail
cd /root/gpufree-data/ACP
source scripts/setup_project_env.sh
export CUDA_VISIBLE_DEVICES=
python artifacts/phase1_diagnosis/C/cpu_traj_829.py
python artifacts/phase1_diagnosis/C/render_exact_keyframes.py
# Optional body-level penetration recount is already saved in penetration_bodies.json.
