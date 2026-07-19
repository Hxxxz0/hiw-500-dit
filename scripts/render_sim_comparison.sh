#!/usr/bin/env bash
set -euo pipefail

CKPT="${1:?usage: render_sim_comparison.sh <checkpoint> [episode=-1] [frames=0,400] [gpu=0]}"
EPISODE="${2:--1}"
FRAMES="${3:-0,400}"
GPU="${4:-${EVAL_GPU:-0}}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONTROLLER_ROOT="${CONTROLLER_ROOT:-$(dirname "$ROOT")/HIW-500-controoler}"
CONTROLLER_PYTHON="${CONTROLLER_PYTHON:-$CONTROLLER_ROOT/.venv/bin/python}"
test -x "$CONTROLLER_PYTHON" || {
  echo "controller Python not found: $CONTROLLER_PYTHON" >&2
  echo "clone/install https://github.com/Hxxxz0/HIW-500-controoler and set CONTROLLER_ROOT" >&2
  exit 1
}

cd "$ROOT"
# shellcheck disable=SC1091
source env.sh >/dev/null
LOG="$(mktemp)"
trap 'rm -f "$LOG"' EXIT
CUDA_VISIBLE_DEVICES="$GPU" .venv/bin/python -u scripts/eval_open_loop.py \
  --checkpoint "$CKPT" --episode "$EPISODE" --frames "$FRAMES" --sim-bundle --no-video \
  2>&1 | tee "$LOG"
OUT_DIR="$(sed -n 's/^\[eval_open_loop\] done -> //p' "$LOG" | tail -1)"
BUNDLE="$OUT_DIR/sim_bundle"
test -f "$BUNDLE/actions.npz" || { echo "bundle not found: $BUNDLE" >&2; exit 1; }

PYTHONPATH="$CONTROLLER_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" MUJOCO_GL=egl \
  "$CONTROLLER_PYTHON" -u -m hiw500.render_bundle \
  --bundle "$BUNDLE" --out "$OUT_DIR/comparison_sim.mp4"
echo "DONE -> $OUT_DIR/comparison_sim.mp4"
