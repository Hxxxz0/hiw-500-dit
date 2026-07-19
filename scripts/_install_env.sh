#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3.12}"

cd "$ROOT"
"$PYTHON" -m venv .venv
.venv/bin/python -m pip install --upgrade pip wheel setuptools

# Install the tested CUDA build first. Set TORCH_INDEX_URL to another official
# PyTorch index when using a different CUDA runtime.
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
.venv/bin/python -m pip install \
  torch==2.10.0 torchvision==0.25.0 torchcodec==0.10.0 \
  --index-url "$TORCH_INDEX_URL"
.venv/bin/python -m pip install -e '.[dev]'

.venv/bin/python - <<'PY'
import lerobot
import torch
from lerobot.policies.multi_task_dit.modeling_multi_task_dit import MultiTaskDiTPolicy
import lerobot_policy_hiw500_dit

print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("lerobot", getattr(lerobot, "__version__", "unknown"))
print("hiw500-dit", lerobot_policy_hiw500_dit.__version__)
print("install OK", MultiTaskDiTPolicy.__name__)
PY
