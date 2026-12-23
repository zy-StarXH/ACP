#!/usr/bin/env bash
# CPU only. Reads B captures only after both arms are complete.
# Does not train, evaluate, recompute official scores, or modify originals.
set -euo pipefail
cd /root/gpufree-data/ACP
source scripts/setup_project_env.sh
export CUDA_VISIBLE_DEVICES=
python artifacts/phase1_diagnosis/C/paired/analyze_paired.py --check-ready
python artifacts/phase1_diagnosis/C/paired/analyze_paired.py --self-test
python artifacts/phase1_diagnosis/C/paired/analyze_paired.py
python artifacts/phase1_diagnosis/C/paired/joint_response.py
