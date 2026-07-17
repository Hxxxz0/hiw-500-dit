#!/usr/bin/env bash
set -euo pipefail
export PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
export PIP_EXTRA_INDEX_URL=https://mirrors.aliyun.com/pytorch-wheels/cu128
export PIP_TRUSTED_HOST=mirrors.aliyun.com
unset PIP_CONSTRAINT || true
cd /mnt/workspace/Jensen/project/hiw500-dit
echo "[$(date +%T)] creating venv"
python3.12 -m venv .venv
.venv/bin/pip install -U pip wheel setuptools 2>&1 | tail -2
echo "[$(date +%T)] installing torch/torchvision (cu128)"
.venv/bin/pip install torch torchvision --extra-index-url https://mirrors.aliyun.com/pytorch-wheels/cu128 2>&1 | tail -3
echo "[$(date +%T)] installing lerobot[multi_task_dit,training] (editable, @24017e96)"
# training -> accelerate + wandb + dataset (datasets/pandas/pyarrow/av/torchcodec/jsonlines)
.venv/bin/pip install -e "/mnt/workspace/Jensen/project/molmoact2/lerobot[multi_task_dit,training]" 2>&1 | tail -5
echo "[$(date +%T)] installing our package + matplotlib"
.venv/bin/pip install -e /mnt/workspace/Jensen/project/hiw500-dit 2>&1 | tail -2
.venv/bin/pip install "matplotlib>=3.7,<4" 2>&1 | tail -1
echo "[$(date +%T)] torch/lerobot install DONE"
.venv/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'ndev', torch.cuda.device_count())"
.venv/bin/python -c "import lerobot, transformers, diffusers; print('lerobot', lerobot.__version__ if hasattr(lerobot,'__version__') else '?', 'transformers', transformers.__version__, 'diffusers', diffusers.__version__)"
.venv/bin/python -c "from lerobot.policies.multi_task_dit.modeling_multi_task_dit import MultiTaskDiTPolicy; print('multi_task_dit import OK')"
echo "[$(date +%T)] ALL_DONE"
