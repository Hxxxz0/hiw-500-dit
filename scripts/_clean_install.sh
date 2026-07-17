#!/usr/bin/env bash
# Clean, churn-free install: pin torch to cu128 FIRST (driver=CUDA12.8), then lerobot
# (which allows torch>=2.7,<2.12, so it never re-resolves torch). Aliyun mirrors.
set -uo pipefail
export PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
export PIP_TRUSTED_HOST=mirrors.aliyun.com
unset PIP_CONSTRAINT || true
export HF_ENDPOINT=https://hf-mirror.com
cd /mnt/workspace/Jensen/project/hiw500-dit
PIP=.venv/bin/pip; PY=.venv/bin/python

echo "[$(date +%T)] STEP1 torch 2.10.0 + torchvision 0.25.0 (cu128, aliyun pytorch mirror)"
$PIP install "torch==2.10.0" "torchvision==0.25.0" \
  --index-url https://mirrors.aliyun.com/pytorch-wheels/cu128 \
  --extra-index-url https://mirrors.aliyun.com/pypi/simple/ 2>&1 | tail -5
$PY -c "import torch;print('[torch]',torch.__version__,'cuda',torch.cuda.is_available())"

echo "[$(date +%T)] STEP2 torchcodec 0.10.0 (pypi; pin so lerobot won't bump it)"
$PIP install "torchcodec==0.10.0" 2>&1 | tail -2

echo "[$(date +%T)] STEP3 lerobot[multi_task_dit,training] @24017e96 (torch already satisfied)"
$PIP install -e "/mnt/workspace/Jensen/project/molmoact2/lerobot[multi_task_dit,training]" 2>&1 | tail -6

echo "[$(date +%T)] STEP4 our package + matplotlib"
$PIP install -e /mnt/workspace/Jensen/project/hiw500-dit 2>&1 | tail -2
$PIP install "matplotlib>=3.7,<4" 2>&1 | tail -1

echo "[$(date +%T)] ===== VERIFY ====="
$PY - <<'PYEOF'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      "ndev", torch.cuda.device_count() if torch.cuda.is_available() else 0)
import transformers, diffusers, accelerate, av, pandas, pyarrow, numpy
print("transformers", transformers.__version__, "diffusers", diffusers.__version__,
      "accelerate", accelerate.__version__, "numpy", numpy.__version__)
from lerobot.policies.multi_task_dit.modeling_multi_task_dit import MultiTaskDiTPolicy
import lerobot_policy_hiw500_dit
print("multi_task_dit + lerobot_policy_hiw500_dit import OK")
PYEOF
echo "[$(date +%T)] CLEAN_DONE"
