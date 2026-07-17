#!/usr/bin/env bash
# Wait for the initial install, then repin torch to cu128 (driver is CUDA 12.8),
# add the training extra + our package + matplotlib, and verify.
set -uo pipefail
export PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
export PIP_EXTRA_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
export PIP_TRUSTED_HOST=mirrors.aliyun.com
unset PIP_CONSTRAINT || true
export HF_ENDPOINT=https://hf-mirror.com
cd /mnt/workspace/Jensen/project/hiw500-dit
PY=.venv/bin/python
PIP=".venv/bin/pip"

echo "[$(date +%T)] waiting for initial install to finish ..."
while pgrep -f "_install_env.sh" >/dev/null 2>&1; do sleep 15; done
echo "[$(date +%T)] initial install done."

echo "[$(date +%T)] repinning torch->2.10.0+cu128 / torchvision 0.25.0 (driver=CUDA12.8)"
$PIP install "torch==2.10.0" "torchvision==0.25.0" \
  --index-url https://mirrors.aliyun.com/pytorch-wheels/cu128 \
  --extra-index-url https://mirrors.aliyun.com/pypi/simple/ 2>&1 | tail -4

echo "[$(date +%T)] pinning torchcodec==0.10.0 (avoid dataset-extra bumping it)"
$PIP install "torchcodec==0.10.0" 2>&1 | tail -2

echo "[$(date +%T)] installing lerobot[training] (accelerate/wandb/dataset/pyav)"
$PIP install -e "/mnt/workspace/Jensen/project/molmoact2/lerobot[training]" 2>&1 | tail -5

echo "[$(date +%T)] installing our package + matplotlib"
$PIP install -e /mnt/workspace/Jensen/project/hiw500-dit 2>&1 | tail -2
$PIP install "matplotlib>=3.7,<4" 2>&1 | tail -1

echo "[$(date +%T)] ===== VERIFY ====="
$PY - <<'PY'
import torch
print("torch", torch.__version__, "cuda_available", torch.cuda.is_available(),
      "ndev", torch.cuda.device_count() if torch.cuda.is_available() else 0)
import transformers, diffusers, accelerate
print("transformers", transformers.__version__, "diffusers", diffusers.__version__, "accelerate", accelerate.__version__)
from lerobot.policies.multi_task_dit.modeling_multi_task_dit import MultiTaskDiTPolicy
print("multi_task_dit import OK")
import lerobot_policy_hiw500_dit
print("lerobot_policy_hiw500_dit import OK")
import av, pandas, pyarrow  # video + sidecar deps
print("av/pandas/pyarrow OK")
PY
echo "[$(date +%T)] FIX_DONE"
