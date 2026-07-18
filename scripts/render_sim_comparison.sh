#!/usr/bin/env bash
# Two-stage open-loop SIM comparison video: model-vs-GT G1 humanoids side by side.
#
# The DiT policy and the gear-WBC MuJoCo renderer live in two incompatible venvs, so this
# runs as two stages joined by an on-disk bundle (no cross-venv import, no network server):
#
#   Stage 1 (hiw500-dit .venv):  eval_open_loop.py --sim-bundle
#              -> outputs/open_loop/<slug>/episode-<NNNNNN>/sim_bundle/{actions.npz, cam_*.mp4, language.jsonl}
#   Stage 2 (HIW-500 .venv):     olmo.eval.g1_wbc.render_action_pair --bundle <sim_bundle>
#              -> .../comparison_sim.mp4  (2x3: MODEL | GT | head ; left wrist | right wrist | info+MSE)
#
# Both stages run on ONE spare GPU (never GPU7 / the training GPUs). Override with SIM_GPU.
#
# Usage:
#   scripts/render_sim_comparison.sh <checkpoint_dir> [episode] [frames] [gpu]
#   scripts/render_sim_comparison.sh outputs/persistent/checkpoints/175000/pretrained_model -1 0,400 6
set -euo pipefail

CKPT="${1:?usage: render_sim_comparison.sh <checkpoint_dir> [episode=-1] [frames=0,400] [gpu=6]}"
EPISODE="${2:--1}"
FRAMES="${3:-0,400}"
SIM_GPU="${SIM_GPU:-${4:-6}}"

HIW_PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MOLMOBOT="${MOLMOBOT:-/mnt/workspace/Jensen/project/MolmoBot/MolmoBot}"
MOLMOSPACES="${MOLMOSPACES:-/mnt/workspace/Jensen/project/molmospaces}"
HIW500_SRC="${HIW500_SRC:-/mnt/workspace/Jensen/project/HIW-500/src}"
SIM_VENV="${SIM_VENV:-/mnt/workspace/Jensen/project/HIW-500/.venv}"

cd "$HIW_PROJECT"
source env.sh >/dev/null 2>&1

echo "=================================================================="
echo " Stage 1/2  DiT open-loop -> sim bundle   (venv: hiw500-dit, GPU $SIM_GPU)"
echo "   checkpoint=$CKPT  episode=$EPISODE  frames=$FRAMES"
echo "=================================================================="
# Capture eval_open_loop's own resolved output dir from its "done -> <dir>" line rather than
# re-deriving the <slug>/episode-<NNNNNN> path in bash (which is easy to get subtly wrong).
STAGE1_LOG="$(mktemp)"
CUDA_VISIBLE_DEVICES="$SIM_GPU" .venv/bin/python scripts/eval_open_loop.py \
  --checkpoint "$CKPT" --episode "$EPISODE" --frames "$FRAMES" --sim-bundle --no-video \
  2>&1 | tee "$STAGE1_LOG"
OUT_DIR="$(sed -n 's/^\[eval_open_loop\] done -> //p' "$STAGE1_LOG" | tail -1)"
rm -f "$STAGE1_LOG"
BUNDLE="$OUT_DIR/sim_bundle"
[[ -n "$OUT_DIR" && -f "$BUNDLE/actions.npz" ]] || { echo "ERROR: bundle not found at $BUNDLE" >&2; exit 1; }

echo "=================================================================="
echo " Stage 2/2  bundle -> G1 humanoid mosaic  (venv: HIW-500, GPU $SIM_GPU, MUJOCO_GL=egl)"
echo "   bundle=$BUNDLE"
echo "=================================================================="
cd "$MOLMOBOT"
CUDA_VISIBLE_DEVICES="$SIM_GPU" MUJOCO_GL=egl HIW500_SRC="$HIW500_SRC" \
PYTHONPATH="$MOLMOSPACES:$MOLMOBOT" \
  "$SIM_VENV/bin/python" -u -m olmo.eval.g1_wbc.render_action_pair \
    --bundle "$BUNDLE" --out "$OUT_DIR/comparison_sim.mp4"

echo "=================================================================="
echo " DONE -> $OUT_DIR/comparison_sim.mp4"
echo "=================================================================="
