#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source env.sh >/dev/null

export HIW_LANG_MODE="${HIW_LANG_MODE:-persistent}"
export HIW_SUBTASK_DROPOUT="${HIW_SUBTASK_DROPOUT:-0.1}"
export HIW_SPLIT_ROLE="${HIW_SPLIT_ROLE:-train}"

GPUS="${GPUS:-0}"
NPROC="${NPROC:-1}"
CFG="${CFG:-outputs/persistent/checkpoints/last/pretrained_model/train_config.json}"
test -f "$CFG" || { echo "checkpoint config not found: $CFG" >&2; exit 1; }

MULTI=()
if [ "$NPROC" -gt 1 ]; then
  MULTI=(--multi_gpu)
fi
CUDA_VISIBLE_DEVICES="$GPUS" accelerate launch "${MULTI[@]}" \
  --num_processes="$NPROC" --mixed_precision=bf16 \
  lerobot_policy_hiw500_dit/train.py --config_path="$CFG" --resume=true
