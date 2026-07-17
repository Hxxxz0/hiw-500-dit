#!/usr/bin/env bash
# Resume the persistent (main) model on 4 GPUs (DDP, effective batch = 4 x per-GPU batch).
# steps/save_freq come from the checkpoint's train_config.json (edited to steps=2e6).
# Used both for the manual relaunch and by the watchdog after a crash.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source env.sh >/dev/null 2>&1

export HIW_LANG_MODE=persistent
export HIW_SUBTASK_DROPOUT=0.1
export HIW_SPLIT_ROLE=train

GPUS="${GPUS:-1,2,3,4}"
NPROC="${NPROC:-4}"
CFG="outputs/persistent/checkpoints/last/pretrained_model/train_config.json"

if [ ! -f "$CFG" ]; then
  echo "no checkpoint config at $CFG" >&2
  exit 1
fi

echo "[$(date '+%m-%d %T')] resume persistent DDP gpus=$GPUS nproc=$NPROC from $CFG" >> train_persistent.log
CUDA_VISIBLE_DEVICES="$GPUS" nohup accelerate launch --multi_gpu --num_processes="$NPROC" \
  --mixed_precision=bf16 \
  lerobot_policy_hiw500_dit/train.py --config_path="$CFG" --resume=true \
  >> train_persistent.log 2>&1 &
echo "launched persistent DDP on GPUs $GPUS (nproc=$NPROC), pid $!"
