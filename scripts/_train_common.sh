# Shared full-training launcher, sourced by train_global.sh / train_persistent.sh.
# Guarantees Phase 1 (global) and Phase 2 (persistent) use IDENTICAL split / seed /
# steps / model structure — only HIW_LANG_MODE differs.

run_full_training() {
  local mode="$1" outdir="$2" jobname="$3"
  export HIW_LANG_MODE="$mode"
  export HIW_SUBTASK_DROPOUT="${HIW_SUBTASK_DROPOUT:-0.1}"   # persistent only; ignored for global
  export HIW_SPLIT_ROLE=train

  local GPUS="${GPUS:-0,2,3,4,5,6}"          # avoid GPU7 (user) and GPU1 (busy)
  local NPROC="${NPROC:-6}"
  local STEPS="${STEPS:-400000}"
  local BSZ="${BSZ:-16}"                      # per-GPU; effective = BSZ * NPROC = 96

  # --multi_gpu only makes sense for >1 process; single-GPU must omit it.
  local MULTI=""; [ "$NPROC" -gt 1 ] && MULTI="--multi_gpu"

  echo "[train] mode=$mode gpus=$GPUS nproc=$NPROC steps=$STEPS bsz/gpu=$BSZ out=outputs/$outdir"
  CUDA_VISIBLE_DEVICES="$GPUS" accelerate launch $MULTI --num_processes="$NPROC" --mixed_precision=bf16 \
    lerobot_policy_hiw500_dit/train.py \
    --policy.type=multi_task_dit --policy.device=cuda --policy.push_to_hub=false \
    --dataset.repo_id=HIW-500-MA2 --dataset.root="$MA2_ROOT" --dataset.video_backend=pyav \
    --policy.horizon=32 --policy.n_action_steps=24 --policy.n_obs_steps=2 \
    --policy.objective=diffusion --policy.noise_scheduler_type=DDPM \
    --policy.num_train_timesteps=100 --policy.num_inference_steps=10 \
    --policy.num_layers=8 --policy.hidden_dim=512 --policy.num_heads=8 \
    --policy.image_resize_shape='[256,256]' --policy.image_crop_shape='[224,224]' \
    --policy.optimizer_lr=2e-5 --policy.vision_encoder_lr_multiplier=0.1 \
    --output_dir="outputs/$outdir" --job_name="$jobname" --seed="${SEED:-100}" \
    --tolerance_s=0.02 \
    --batch_size="$BSZ" --steps="$STEPS" --save_freq="${SAVE_FREQ:-10000}" --log_freq=100 \
    --num_workers="${NUM_WORKERS:-8}" --wandb.enable="${WANDB:-true}"
}
