#!/bin/bash
# Print the prepared robust commands. Does not export HOME and does not evaluate.
cd /root/gpufree-data/ACP
source scripts/setup_project_env.sh
CKPT_ARG="${CKPT:-/PATH/TO/model.pt}"
echo "fixed"
python scripts/p1eval_select.py --cohort fixed --checkpoint "$CKPT_ARG" --out "${OUT_FIXED:-/PATH/TO/robust_fixed_seed42.json}"
echo "full"
python scripts/p1eval_select.py --cohort full --checkpoint "$CKPT_ARG" --out "${OUT_FULL:-/PATH/TO/robust_full.json}"
echo "aggregate"
echo 'python scripts/p1eval_aggregate.py --eval "$OUT" --out "$OUT.by_category.json"'
