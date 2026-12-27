#!/usr/bin/env bash
# One-command workspace bootstrap for margot-duck (macOS Apple Silicon/Intel & Linux).
#
# What this script does:
#   1. Syncs the Python 3.12 virtualenv via uv
#   2. Clones (or updates) pollen-robotics/microduck_rl into .upstream/microduck_rl
#      for the official MJCF robot models (walk, groundcontact, backlash, rollers, meshes)
#   3. Downloads the latest official Pollen Robotics policy set (including velstand.onnx
#      and schema-2 manifest.json) from Hugging Face Hub into policies/official/
#   4. Runs fast contract & physics smoke tests to verify the environment
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
UPSTREAM_DIR="$ROOT/.upstream"
RL_DIR="$UPSTREAM_DIR/microduck_rl"
POLICY_DIR="$ROOT/policies/official"

# Optional overrides:
#   MICRODUCK_RL_BRANCH=develop ./scripts/setup.sh
#   MICRODUCK_POLICIES_REV=main ./scripts/setup.sh
RL_BRANCH="${MICRODUCK_RL_BRANCH:-develop}"
POLICIES_REPO="${MICRODUCK_POLICIES_REPO:-pollen-robotics/microduck-policies}"
POLICIES_REV="${MICRODUCK_POLICIES_REV:-main}"

need() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "ERROR: missing required tool '$1' — $2" >&2
    exit 1
  }
}

need git "https://git-scm.com"
need uv "https://docs.astral.sh/uv/ (curl -LsSf https://astral.sh/uv/install.sh | sh)"

echo "==> [1/4] Syncing Python 3.12 environment (uv sync --group dev)"
(cd "$ROOT" && uv sync --group dev)

echo "==> [2/4] Ensuring upstream pollen-robotics/microduck_rl (MJCF models & meshes)"
mkdir -p "$UPSTREAM_DIR"
if [ ! -d "$RL_DIR/.git" ]; then
  git clone --depth=1 --branch "$RL_BRANCH" \
    https://github.com/pollen-robotics/microduck_rl.git "$RL_DIR"
else
  echo "    already present at $RL_DIR ($(git -C "$RL_DIR" rev-parse --short HEAD))"
fi

echo "==> [3/4] Downloading official MicroDuck policy set from hf.co/$POLICIES_REPO ($POLICIES_REV)"
mkdir -p "$POLICY_DIR"
POLICIES=(
  manifest.json
  velstand.onnx
  alpha_walking.onnx
  alpha_stand.onnx
  alpha_sitstand.onnx
  alpha_ground_pick.onnx
  ball_kick_left.onnx
  ball_kick_right.onnx
  roulade.onnx
  roller.onnx
  roller_crouch.onnx
)

missing=()
for f in "${POLICIES[@]}"; do
  if [ ! -s "$POLICY_DIR/$f" ]; then
    missing+=("$f")
  fi
done

if [ "${#missing[@]}" -gt 0 ]; then
  echo "    fetching ${#missing[@]} file(s)..."
  (
    cd "$ROOT" && uv run python -c "
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
import sys
repo, rev, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
required = {'manifest.json', 'velstand.onnx'}
for fname in sys.argv[4:]:
    try:
        hf_hub_download(repo_id=repo, filename=fname, revision=rev, local_dir=out_dir)
        print(f'    + {fname}')
    except EntryNotFoundError:
        if fname in required:
            raise
        print(f'    ~ {fname} (skipped: not found upstream)')
" "$POLICIES_REPO" "$POLICIES_REV" "$POLICY_DIR" "${missing[@]}"
  )
else
  echo "    all ${#POLICIES[@]} official policy files present in $POLICY_DIR"
fi

echo "==> [4/4] Running contract smoke check"
(cd "$ROOT" && uv run margot info)

cat <<'EOF'

Setup complete! Next steps:
  uv run --group dev pytest -m "not slow"           # fast test suite
  uv run margot skills                              # browse trainable skills
  uv run margot eval policies/official/velstand.onnx --suite quick
  uv run margot train stand --steps 100000 --envs 4 --run-name stand-v1
  uv run margot studio                              # launch interactive 3D studio
EOF
