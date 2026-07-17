# hiw500-dit environment — `source env.sh`
# Alibaba Cloud DSW: pip+venv, Aliyun mirrors, cu128. Independent venv from molmoact2.

# ---- pip mirrors (DSW) ----
export PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
export PIP_EXTRA_INDEX_URL=https://mirrors.aliyun.com/pytorch-wheels/cu128
export PIP_TRUSTED_HOST=mirrors.aliyun.com
unset PIP_CONSTRAINT 2>/dev/null || true

# ---- HF mirror + cache (CLIP weights) ----
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HOME=${HF_HOME:-/mnt/workspace/Jensen/cache/huggingface}

# ---- lerobot ----
export LEROBOT_VIDEO_BACKEND=pyav

# ---- data / artifacts ----
export HIW_PROJECT=/mnt/workspace/Jensen/project/hiw500-dit
export MA2_ROOT=/mnt/workspace/Jensen/dataset/HIW-500-MA2
export SRC_ROOT=/mnt/data/oss/Jensen/dataset/HIW-500-LeRobot
export HIW_SIDECAR_DIR=$HIW_PROJECT/artifacts/lang_sidecar
export HIW_SPLIT=$HIW_PROJECT/artifacts/split/train_val_split.json

# ---- activate venv ----
if [ -f "$HIW_PROJECT/.venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$HIW_PROJECT/.venv/bin/activate"
fi

echo "hiw500-dit env ready | MA2_ROOT=$MA2_ROOT | sidecar=$HIW_SIDECAR_DIR"
