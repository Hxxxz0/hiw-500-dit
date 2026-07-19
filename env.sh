# Source this file from any checkout location: `source env.sh`.

HIW_PROJECT="${HIW_PROJECT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
export HIW_PROJECT
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export LEROBOT_VIDEO_BACKEND="${LEROBOT_VIDEO_BACKEND:-pyav}"

# Data is intentionally not guessed. Set these before commands that need it.
export MA2_ROOT="${MA2_ROOT:-}"
export HIW500_LEROBOT_ROOT="${HIW500_LEROBOT_ROOT:-}"
export HIW_SIDECAR_DIR="${HIW_SIDECAR_DIR:-$HIW_PROJECT/artifacts/lang_sidecar}"
export HIW_SPLIT="${HIW_SPLIT:-$HIW_PROJECT/artifacts/split/train_val_split.json}"

if [ -f "$HIW_PROJECT/.venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$HIW_PROJECT/.venv/bin/activate"
fi

echo "hiw500-dit env ready | project=$HIW_PROJECT | MA2_ROOT=${MA2_ROOT:-<unset>}"
