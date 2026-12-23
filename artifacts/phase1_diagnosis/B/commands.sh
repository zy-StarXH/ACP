#!/bin/bash
# B Phase1_diagnosis reproduction commands (run from project root after loading env).
set -euo pipefail
cd /root/gpufree-data/ACP
source scripts/setup_project_env.sh

# CPU static proof / source constants (no GPU)
CUDA_VISIBLE_DEVICES="" python -u artifacts/phase1_diagnosis/B/scripts/static_check.py

# Arm 1: original robust action noise 0.1 (six clips x 8 episodes, single batch of 48 envs, seed 42)
python -u artifacts/phase1_diagnosis/B/scripts/run_arm.py --arm base \
  --outdir artifacts/phase1_diagnosis/B/arm_base \
  > artifacts/phase1_diagnosis/B/arm_base.log 2>&1

# Record GPU wall budget for arm_base (also written by run_arm.py)
python -u artifacts/phase1_diagnosis/B/scripts/budget.py --add artifacts/phase1_diagnosis/B/arm_base/run_meta.json

# Arm 2: identical except the action-noise multiplier is 0 (sampling retained: --noise 0.0)
python -u artifacts/phase1_diagnosis/B/scripts/run_arm.py --arm noise0 \
  --outdir artifacts/phase1_diagnosis/B/arm_noise0 \
  > artifacts/phase1_diagnosis/B/arm_noise0.log 2>&1
python -u artifacts/phase1_diagnosis/B/scripts/budget.py --add artifacts/phase1_diagnosis/B/arm_noise0/run_meta.json

# Pair verification + CSVs + report inputs (CPU only, reads raw JSON and capture.npz)
CUDA_VISIBLE_DEVICES="" python -u artifacts/phase1_diagnosis/B/scripts/compare_pair.py

# CPU post-processing: evidence tables, actor/normalizer check, sidecar target check, WM state export
CUDA_VISIBLE_DEVICES="" python -u artifacts/phase1_diagnosis/B/scripts/evidence_summary.py
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python -u artifacts/phase1_diagnosis/B/scripts/verify_actor_cpu.py
CUDA_VISIBLE_DEVICES="" python -u artifacts/phase1_diagnosis/B/scripts/validate_targets.py
CUDA_VISIBLE_DEVICES="" python -u artifacts/phase1_diagnosis/B/scripts/export_wm_state.py
