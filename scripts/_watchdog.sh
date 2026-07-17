#!/usr/bin/env bash
# Overnight watchdog: keep ONLY the persistent (main) run alive on 4 GPUs.
# (global baseline was intentionally stopped; we now focus all GPUs on persistent to
#  train several epochs and find the ceiling.) If persistent's процess is gone AND a
# checkpoint exists, resume it on 4 GPUs via resume_persistent_4gpu.sh. Polls every 5 min.
cd /mnt/workspace/Jensen/project/hiw500-dit
# shellcheck disable=SC1091
source env.sh >/dev/null 2>&1

WD_GPUS="${WD_GPUS:-1,2,3,4}"
WD_NPROC="${WD_NPROC:-4}"

persistent_alive() {
  for pid in $(pgrep -f 'lerobot_policy_hiw500_dit/train.py' 2>/dev/null); do
    comm=$(cat "/proc/$pid/comm" 2>/dev/null || echo "")
    case "$comm" in python*|pt_main*|python3*) return 0 ;; esac
  done
  return 1
}

echo "[$(date '+%m-%d %T')] watchdog started (persistent-only, gpus=$WD_GPUS nproc=$WD_NPROC)" >> watchdog.log
while true; do
  if ! persistent_alive; then
    cfg="outputs/persistent/checkpoints/last/pretrained_model/train_config.json"
    if [ -f "$cfg" ]; then
      echo "[$(date '+%m-%d %T')] watchdog: persistent DOWN -> resume 4gpu" >> watchdog.log
      GPUS="$WD_GPUS" NPROC="$WD_NPROC" bash scripts/resume_persistent_4gpu.sh >> watchdog.log 2>&1
      sleep 120   # give it time to spin up before the next liveness check
    else
      echo "[$(date '+%m-%d %T')] watchdog: persistent down but no checkpoint; leaving it." >> watchdog.log
    fi
  fi
  sleep 300
done
