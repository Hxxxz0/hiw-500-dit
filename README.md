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
  policy/                      # Phase-3 (optional) multi_task_dit_hiw subclass (aux heads)
scripts/
  build_lang_sidecar.py        # source language_persistent -> sidecar (+ strict alignment) + 95/5 split
  check_dataset.py             # dataset invariants + wrapper demo
  train_smoke.sh               # Phase 0 smoke
  train_global.sh / train_persistent.sh   # Phase 1 / Phase 2 (identical config, only text mode differs)
  validate_checkpoint.py       # offline val metrics
  generate_actions.py          # offline chunk generation + pred-vs-GT viz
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

## Future Work (NOT implemented in this stage)

Deployment-side lookahead (`use_deploy_lookahead`, predicted-next-subtask injection into
action conditioning, `select_action(next_subtask=...)`, boundary-gated lookahead), online
sub-task recognition feeding the policy, an online planner interface, MolmoBot / `g1_wbc`
adapter, real-robot closed-loop, and any network serving. Phase 3 auxiliary supervision
(`next_subtask` / `boundary_soon` heads on the fused observation features) is optional and
only pursued after Phase 1/2 are stable; it never feeds the action model or deployment.
