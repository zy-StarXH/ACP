#!/bin/bash
# Reproducible Phase 0 environment setup for role B (project-local only).
# Usage: cd /root/gpufree-data/ACP && bash scripts/env_setup.sh
# Installs locked dependencies into .conda/acp (Python 3.11) using hash-verified
# wheels from a PyPI mirror (TUNA), with mjlab pinned to upstream 447b0ed and the
# recorded minimal InstinctMJ compatibility patch.
set -euo pipefail
cd /root/gpufree-data/ACP
source scripts/setup_project_env.sh
source scripts/env_activate.sh 2>/dev/null || true
export UV_DEFAULT_INDEX="https://pypi.tuna.tsinghua.edu.cn/simple"
UV=/etc/.gpufree/uv/uv
MJLAB_COMMIT=447b0edb93844cc6ea25ff1a0aab8dd8ee173730
INSTINCTMJ_COMMIT=a79a54086d8f070cd6441607136dd8a237894f19
COMPAT_PATCH="$PROJECT_ROOT/configs/instinctmj_mjlab_compat.patch"
mkdir -p "$PROJECT_ROOT/artifacts/phase0/environment"
if [[ -f PROJECT_STATE.json && -x "$ACP_PREFIX/bin/python" ]] && "$ACP_PREFIX/bin/python" -c 'import json,sys; sys.exit("E02" not in json.load(open("PROJECT_STATE.json"))["completed_tasks"])'; then
  exec "$ACP_PREFIX/bin/python" scripts/check_resume.py
fi

if [[ ! -x "$ACP_PREFIX/bin/python" ]]; then
  CONDA_REGISTER_ENVS=false conda create -p "$ACP_PREFIX" --override-channels \
    -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge \
    python=3.11 pip -y
fi

if [[ ! -d "$PROJECT_ROOT/mjlab/.git" ]]; then
  git clone https://github.com/mujocolab/mjlab.git "$PROJECT_ROOT/mjlab"
fi
git -C "$PROJECT_ROOT/mjlab" fetch --depth=1 origin "$MJLAB_COMMIT" || true
git -C "$PROJECT_ROOT/mjlab" checkout "$MJLAB_COMMIT"


if [[ ! -d "$PROJECT_ROOT/InstinctMJ/.git" ]]; then
  git clone --branch acp https://github.com/project-instinct/InstinctMJ.git "$PROJECT_ROOT/InstinctMJ"
fi
git -C "$PROJECT_ROOT/InstinctMJ" checkout "$INSTINCTMJ_COMMIT"
if ! git -C "$PROJECT_ROOT/InstinctMJ" apply --reverse --check "$COMPAT_PATCH" 2>/dev/null; then
  git -C "$PROJECT_ROOT/InstinctMJ" apply "$COMPAT_PATCH"
fi

for repo in mjlab InstinctMJ; do
  patch="$PROJECT_ROOT/configs/${repo}_e10.patch"
  if ! git -C "$repo" apply --reverse --check "$patch" 2>/dev/null; then
    git -C "$repo" apply "$patch"
  fi
done

(cd "$PROJECT_ROOT/InstinctMJ" && "$UV" export --frozen --no-dev --no-emit-project \
  --format requirements-txt --output-file "$PROJECT_ROOT/artifacts/phase0/environment/requirements-lock.txt")
grep -v '^-e ' "$PROJECT_ROOT/artifacts/phase0/environment/requirements-lock.txt" \
  | grep -v '^instinct-rl @ ' > "$PROJECT_ROOT/artifacts/phase0/environment/requirements-registry.txt"

"$UV" pip install --python "$ACP_PREFIX/bin/python" --no-deps --require-hashes \
  -r "$PROJECT_ROOT/artifacts/phase0/environment/requirements-registry.txt"
"$UV" pip install --python "$ACP_PREFIX/bin/python" --no-deps -e "$PROJECT_ROOT/mjlab"
"$UV" pip install --python "$ACP_PREFIX/bin/python" --no-deps \
  "instinct-rl @ git+https://github.com/project-instinct/instinct_rl.git@3a2844890387eda6d93a4465cdef9e767aba8546"
"$UV" pip install --python "$ACP_PREFIX/bin/python" --no-deps -e "$PROJECT_ROOT/InstinctMJ"
"$ACP_PREFIX/bin/python" -m pip check
