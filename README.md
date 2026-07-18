# hiw500-dit — Oracle Persistent-Conditioned Multi-Task DiT on HIW-500 (offline)

Trains LeRobot's **Multi-Task DiT** (DiT + CLIP image/text conditioning, diffusion
action generation) on the full **HIW-500-MA2** dataset (23,743 eps · 40.8M frames ·
30 fps · 3 cams @ 480×640 · 21-D gear-WBC action). This stage is **offline only**:
train, checkpoint, resume, validation-set metrics, and offline action generation.

## Method positioning

**Oracle Persistent-Conditioned Multi-Task DiT.** The current sub-task fed to CLIP
is taken from the dataset's **ground-truth `language_persistent` timeline** (looked up
per frame by `episode_index` + `timestamp` from a precomputed sidecar). This is an
**oracle** language condition — we do **not** claim online hierarchical planning and do
**not** infer the current sub-task from vision at test time. A **global-task-only
baseline** is trained under identical settings to quantify whether the persistent
sub-task condition helps.

Text templates (fixed):
- global baseline: `Task: {global_task}.`
- persistent (main): `Task: {global_task}. Current step: {active_subtask}.` (~10% sub-task dropout)

`language_events` is empty in this dump: a read interface is kept but it never
participates in text construction (no synthesised pseudo-events).

## Layout

```
lerobot_policy_hiw500_dit/     # installable package (distribution name = lerobot_policy_hiw500_dit)
  train.py                     # custom lerobot-train entry: injects split + language wrapper
  data/lang_sidecar.py         # sidecar loader + vendored parse_timeline/frame_contents + templates
  data/language_conditioned_dataset.py  # LeRobotDataset wrapper: 21-D state remap + composed text
  open_loop/                   # open-loop dataset-replay eval (replay / runner / metrics / render / bundle)
  policy/                      # Phase-3 (optional) multi_task_dit_hiw subclass (aux heads)
scripts/
  build_lang_sidecar.py        # source language_persistent -> sidecar (+ strict alignment) + 95/5 split
  check_dataset.py             # dataset invariants + wrapper demo
  train_smoke.sh               # Phase 0 smoke
  train_global.sh / train_persistent.sh   # Phase 1 / Phase 2 (identical config, only text mode differs)
  validate_checkpoint.py       # offline val metrics (teacher-forced)
  generate_actions.py          # offline tiled independent-chunk generation + per-dim pred-vs-GT viz
  eval_open_loop.py            # open-loop dataset replay -> 2D-lanes MP4 (+ --sim-bundle for the sim renderer)
  render_sim_comparison.sh     # two-stage: DiT bundle -> G1 humanoid sim mosaic (model vs GT)
artifacts/lang_sidecar/        # episode_lang.parquet + subtask_vocab_hiw.json
artifacts/split/               # train_val_split.json (fixed 95/5, seeded)
```

## Setup (Alibaba Cloud DSW — pip + venv, Aliyun mirrors, cu128)

```bash
cd /mnt/workspace/Jensen/project/hiw500-dit
bash scripts/_install_env.sh          # venv + torch(cu128) + lerobot[multi_task_dit]@24017e96 + CLIP cache
source env.sh                         # mirrors, HF mirror, MA2_ROOT, sidecar/split paths, activate venv
pip install -e .                      # installs lerobot_policy_hiw500_dit (import name == distribution name)
python -c "import lerobot_policy_hiw500_dit; print('registration import OK')"
```

## Pipeline (run in order)

| Step | Command | Expected |
|---|---|---|
| 1. registration | `python -c "import lerobot_policy_hiw500_dit"` | imports clean; plugin auto-discovered by lerobot |
| 2. sidecar | `python scripts/build_lang_sidecar.py` | `episode_lang.parquet` (23,743 rows), `subtask_vocab_hiw.json`, split; **raises on any source↔MA2 misalignment** |
| 3. dataset check | `python scripts/check_dataset.py` | `DATASET CHECK PASSED` (21-D action/state, 3×480×640, non-empty task, wrapper 21-D state + templates) |
| 4. smoke (Phase 0) | `bash scripts/train_smoke.sh` | ~200 steps, loss decreasing, no NaN, checkpoint written under `outputs/smoke/` |
| 5. baseline (Phase 1) | `bash scripts/train_global.sh` | 6-GPU run, `Task: {global}.`, checkpoints under `outputs/global/` |
| 6. main (Phase 2) | `bash scripts/train_persistent.sh` | same config, `Task: {global}. Current step: {sub}.`, `outputs/persistent/` |
| 7. validate + gen | `python scripts/validate_checkpoint.py --checkpoint <ckpt> --mode persistent` ; `python scripts/generate_actions.py --checkpoint <ckpt> --mode persistent` | `val_metrics.json` (loss, MSE/L1, per-block, grouped) ; `gen_ep*.npz` + `.png` |

Config: `diffusion/DDPM (100 train / 10 infer)`, `n_obs_steps=2`, `horizon=32`,
`n_action_steps=24`, `num_layers=8`, `hidden_dim=512`, `num_heads=8`, `lr=2e-5`,
`vision_encoder_lr_multiplier=0.1`, `image_resize=[256,256]`, `image_crop=[224,224]`,
`bf16`. GPUs `{0,2,3,4,5,6}` (avoid GPU7 user / GPU1 busy), `batch_size=16`/GPU →
effective 96. Milestones (1 epoch ≈ 40.8M/96 ≈ **425k** steps): 10k pipeline · 50k first
validation · 100k≈0.24 ep · 200k≈0.47 ep · 400k≈0.94 ep.

Resume: `accelerate launch ... lerobot_policy_hiw500_dit/train.py --config_path=outputs/<run>/checkpoints/last/pretrained_model/train_config.json --resume=true` (env vars from the train script must be re-exported).

## Notes / gotchas

- **State selection.** MA2 has `observation.state` (29-D joints) *and* `observation.state.wbc`
  (21-D). The wrapper remaps the 21-D `.wbc` onto `observation.state` (meta features + stats
  and per item) so the policy's `robot_state_dim=21` and the normalizer uses 21-D stats.
- **Split** is episode-level 95/5, fixed in `artifacts/split/train_val_split.json`; Phase 1
  and Phase 2 use the same split / seed / steps / model — only the text mode differs.
- **Aux targets** (Phase 3) ride `observation.aux.*` (lerobot's `batch_to_transition` drops
  arbitrary top-level keys; `observation.`-prefixed keys pass through).

## Open-loop evaluation (dataset replay) — `scripts/eval_open_loop.py`

Feeds **recorded** HIW-500-MA2 observations of one episode to a checkpoint, frame by frame,
through the **public** path (saved preprocessor → `select_action` → saved postprocessor), and
compares the predicted 21-D action to the recorded GT. **Predicted actions are never executed**
(true open loop) — no simulator, no WBC controller, no success-rate metric.

- **Temporal mode `observation_replay` (deployment-faithful):** `select_action` re-plans every
  `n_action_steps`=24 frames (0.8 s @ 30 fps) and executes its own chunk tail in between; one
  physical action per frame, aligned to GT at the **same** frame (**offset 0**). This exposes the
  real open-loop chunk-staleness cost (arms drift mid-chunk) — expect higher error than the
  teacher-forced `validate_checkpoint.py` (e.g. 175k: replay L1 ≈ 0.16 on ep15 frames 0–400 vs
  teacher-forced ≈ 0.04), which is the point.
- **Language:** oracle persistent timeline (`language_source=oracle_persistent_sidecar` in the
  manifest) — valid only for this exact aligned replay, **not** online sub-task inference.
- **Normalization:** the checkpoint's own saved processors (no hand-rolled min-max).

```bash
export MA2_ROOT=/mnt/workspace/Jensen/dataset/HIW-500-MA2 HIW_SIDECAR_DIR=$PWD/artifacts/lang_sidecar \
       HIW_SPLIT=$PWD/artifacts/split/train_val_split.json HF_HOME=/mnt/workspace/Jensen/cache/huggingface \
       LEROBOT_VIDEO_BACKEND=pyav
CUDA_VISIBLE_DEVICES=0 python scripts/eval_open_loop.py \
  --checkpoint outputs/persistent/checkpoints/175000/pretrained_model --episode -1 --frames 0,400
```

Outputs under `outputs/open_loop/<ckpt-slug>/episode-<NNNNNN>/`: `comparison.mp4` (3 recorded
cameras + status/prompt panel + GT-vs-pred trace lanes per body block, H.264/yuv420p),
`trajectory.npz`, `metrics.json` (overall / per-block / per-dim L1 & MSE + pred-vs-GT jerk),
`manifest.json` (contract + provenance), `language.jsonl`. Runs on a spare GPU (`CUDA_VISIBLE_DEVICES=0`)
so it never touches training GPUs.

> Distinct from `generate_actions.py`, which tiles **independent teacher-forced** chunks from
> recorded observations (a static per-dim diagnostic, not a deployment-faithful rollout).

### Sim comparison video (humanoid GT vs model) — `scripts/render_sim_comparison.sh`

The 2D `comparison.mp4` above is numerically faithful but not *intuitive* — you can't see how
the robot would actually move. This renders the same open-loop rollout as **two side-by-side G1
humanoids in MuJoCo**, driven **exactly like the reference `openloop_in_scene.py`**:

- **MODEL open-loop** = the model's predicted 21-D action → raw base command + EE-IK arms from
  the predicted end-effector poses.
- **GT replay** = the recorded action's raw base command + the **recorded joint angles** (no IK)
  — so it reproduces the real robot faithfully (walks / leans / arms match the recorded cameras).

Layout matches the reference `openloop_picktrash.mp4` (1920×960 @ dataset fps):

```
[ MODEL open-loop 3rd-person | GT replay 3rd-person | data: head       ]
[ data: left wrist           | data: right wrist     | info + running MSE ]
```

**Two-stage pipeline (two venvs).** DiT inference needs this project's venv; the gear-WBC sim
needs the separate **HIW-500 venv** (mujoco 3.3.6 + molmo_spaces). They can't be merged, so the
stages are joined by an on-disk bundle — no cross-venv import, no network server:

- **Stage 1** (`.venv`): `eval_open_loop.py --sim-bundle` writes `sim_bundle/` (`actions.npz` =
  aligned `pred`/`gt` (N,21) + `gt_arm_joints` (N,14) recorded joints + `cam_head.mp4`/
  `cam_left_wrist.mp4`/`cam_right_wrist.mp4` + `language.jsonl`).
- **Stage 2** (HIW-500 `.venv`): `olmo.eval.g1_wbc.render_action_pair --bundle <sim_bundle>`
  drives two empty-ground gear-WBC G1 worlds and tiles the 2×3 mosaic → `comparison_sim.mp4`
  (+ `comparison_sim_metrics.npz`).

```bash
# one command runs both stages on ONE spare GPU (never GPU7 / training GPUs)
scripts/render_sim_comparison.sh outputs/persistent/checkpoints/175000/pretrained_model -1 0,400 6
```

**Why GT uses recorded joints, not IK.** An earlier version drove *both* worlds by EE-IK from
the action and looked wrong: the recorded gear-WBC "torso-rpy" dims (3:6) swing large on some
episodes (ep15 roll goes 0 → ~1.4 → back to ~0.1 rad — real articulated leaning, not drift),
and IK-ing the action's leading EE target on top of that produced contorted arms even for GT.
Matching `openloop_in_scene.py` fixes it: GT is posed from the **recorded joint angles**
(`observation.state[15:29]`), so it is the actual robot — it walks, leans, and its arms match
the wrist/head cameras. `--freeze-base` (off by default) is available for an upright arms-only
view when an episode's base motion is distracting.

**Cross-repo note:** Stage 2 (`render_action_pair.py`) intentionally lives in the MolmoBot
`olmo/eval/g1_wbc/` package (next to `openloop_in_scene.py`, whose `World`/mosaic helpers +
`ee_ik.ArmIK` it reuses) because it must import mujoco/molmo_spaces — it can't run in this
venv. It is a **generic action-pair→sim renderer**: it reads only the bundle and knows nothing
about the policy, dataset, or any `/act` server. Both robots stay standing on empty ground
(min_z > 0.5); the info panel reports running **non-gripper** MSE (grippers are binary [0,1],
excluded to avoid dominating the number).

### Interpreting the result (train vs val — read this before saying "the model looks bad")

On a **held-out (val) episode** the MODEL arm visibly diverges from GT. This is **not** a
pipeline bug — it is a **train/val generalization gap concentrated in EE rotation (wrist rpy)**.
Teacher-forced physical L1:

| ep | split | EE position | EE rotation |
|---|---|---|---|
| 0 / 2 / 4 | train | 0.003–0.013 | **0.014–0.080** |
| 15 | val | 0.065 | **0.361** |

Ruled out as causes: chunk staleness (teacher-forced vs the 24-chunk replay differ only ~14%);
input/normalization (base + EE position + gripper are near-perfect teacher-forced — a norm bug
would corrupt those too); angle wrapping (raw L1 ≈ wrap-corrected). The small val *denoising*
loss (~0.009, normalized, averaged over all dims and noise levels) does not capture the
sampled-rotation error on unseen episodes. **For an intuitive good-looking demo, render a TRAIN
episode** — its sim MSE is ~30× lower (ep0 0.006 vs ep15 0.18) and the two humanoids nearly
overlap. The reference `openloop_picktrash.mp4` looked good for the same reason: its VLA was
fine-tuned *including* those episodes. Improvement here comes from more training, not a code fix.

```bash
# a clean-looking demo on a training episode (the model has seen it):
scripts/render_sim_comparison.sh outputs/persistent/checkpoints/200000/pretrained_model 0 0,400 6
```

## Status

- **Phase 2 (persistent, the main model) is training** — 4-GPU DDP on GPU 1–4, effective batch
  256, toward `steps=800000`; around step 200k as of 2026-07-18, loss still slowly decreasing.
  Resume/watchdog: `scripts/resume_persistent_4gpu.sh` / `scripts/_watchdog.sh`.
- Phase 1 (global baseline) stopped early to focus compute on persistent. Phase 3 (aux) deferred.
- All eval tooling above is built and verified. Run evals on a **spare GPU (5 or 6)** — never the
  training GPUs (1–4) or GPU 7 (a user's program). See `CLAUDE.md` for the full operational guide.

## Future Work (NOT implemented in this stage)

Deployment-side lookahead (`use_deploy_lookahead`, predicted-next-subtask injection into
action conditioning, `select_action(next_subtask=...)`, boundary-gated lookahead), online
sub-task recognition feeding the policy, an online planner interface, MolmoBot / `g1_wbc`
adapter, real-robot closed-loop, and any network serving. Phase 3 auxiliary supervision
(`next_subtask` / `boundary_soon` heads on the fused observation features) is optional and
only pursued after Phase 1/2 are stable; it never feeds the action model or deployment.
