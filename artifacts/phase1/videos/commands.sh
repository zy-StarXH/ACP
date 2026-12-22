#!/bin/bash
# Offline render of real captured trajectories. Does not rerun evaluation.
cd /root/gpufree-data/ACP && source scripts/setup_project_env.sh
export CUDA_VISIBLE_DEVICES=""
python scripts/p1video.py --verify-results
# EGL render unsets CUDA_VISIBLE_DEVICES only inside the render process.
python scripts/p1video.py --render-selected --out-dir artifacts/phase1/videos --stride 5 --video-fps 10
# Single case:
# python scripts/p1video.py --render --from-results --clip box_down__zc2_s1_000398 --episode 4 --out artifacts/phase1/videos/descent_success_ep4.mp4
