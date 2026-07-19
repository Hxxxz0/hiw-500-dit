#!/usr/bin/env bash
# Phase 0 smoke: stock multi_task_dit, NATIVE task text (MA2 sub-task), 21-D state,
# a handful of episodes, ~200 steps. Validates the whole pipeline (data read, 3 images,
# 21-D state/action, CLIP, diffusion loss no-NaN, multi-GPU + checkpoint). NOT an eval.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source env.sh

export HIW_LANG_MODE=native
export HIW_SUBTASK_DROPOUT=0.0

GPUS="${GPUS:-0}"
NPROC="${NPROC:-1}"
STEPS="${STEPS:-200}"
: "${MA2_ROOT:?set MA2_ROOT to the prepared HIW-500-MA2 dataset}"

MULTI=()
if [ "$NPROC" -gt 1 ]; then
  MULTI=(--multi_gpu)
fi

echo "[smoke] gpus=$GPUS nproc=$NPROC steps=$STEPS"
CUDA_VISIBLE_DEVICES="$GPUS" accelerate launch "${MULTI[@]}" --num_processes="$NPROC" --mixed_precision=bf16 \
  lerobot_policy_hiw500_dit/train.py \
  --policy.type=multi_task_dit --policy.device=cuda --policy.push_to_hub=false \
  --dataset.repo_id=HIW-500-MA2 --dataset.root="$MA2_ROOT" --dataset.video_backend=pyav \
  --dataset.episodes='[0,1,2,3,4,5,6,7]' \
  --policy.horizon=32 --policy.n_action_steps=24 --policy.n_obs_steps=2 \
  --policy.objective=diffusion --policy.noise_scheduler_type=DDPM \
  --policy.num_train_timesteps=100 --policy.num_inference_steps=10 \
  --policy.num_layers=6 --policy.hidden_dim=512 --policy.num_heads=8 \
  --policy.image_resize_shape='[256,256]' --policy.image_crop_shape='[224,224]' \
  --policy.optimizer_lr=2e-5 --policy.vision_encoder_lr_multiplier=0.1 \
  --output_dir=outputs/smoke --job_name=smoke --tolerance_s=0.02 \
  --batch_size=2 --steps="$STEPS" --save_freq="$STEPS" --log_freq=10 --num_workers=2 --wandb.enable=false
