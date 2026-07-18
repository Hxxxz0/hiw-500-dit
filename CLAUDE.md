# CLAUDE.md — hiw500-dit

Guidance for Claude Code when working in this repo. Operational + non-obvious bits; the
`README.md` has the full method/pipeline. These instructions override default behavior.

## What this project is

`hiw500-dit` trains LeRobot's native **Multi-Task DiT** (DiT + CLIP image/text conditioning,
DDPM diffusion, 21-D gear-WBC actions) on the full **HIW-500-MA2** dataset (23,743 eps / 40.8M
frames / 30 fps / 3 cams @ 480×640). Method = **Oracle Persistent-Conditioned**: CLIP text =
`Task: {global}. Current step: {active_subtask}.`, the sub-task read per-frame from the GT
`language_persistent` timeline (a precomputed sidecar) — an *oracle* condition, not online
inference. A **global-task-only baseline** is trained identically to isolate the sub-task's value.
Scope is **offline only** (train / checkpoint / resume / val metrics / offline action generation +
visualization). No deployment, online planning, closed loop, or network serving.

The `multi_task_dit` policy lives only in the `allenai/lerobot` fork (submodule
`molmoact2/lerobot` @ `24017e96`); this repo is an installable plugin
(`lerobot_policy_hiw500_dit`, auto-discovered by lerobot's `lerobot_policy_` prefix) with a
~30-line custom `train.py` that injects the split + language wrapper.

## Current status (keep this updated)

- **Phase 2 (persistent, the main model) is training now**: 4-GPU DDP on **GPU 1,2,3,4**
  (`accelerate launch --num_processes=4`), per-GPU batch 64 → effective 256, `steps=800000`
  (~1.9 epochs), `save_freq=25000`, resuming from `checkpoints/last`. As of 2026-07-18 it is
  around **step 200k** and climbing; loss still slowly decreasing (~0.009). Launch/resume:
  `bash scripts/resume_persistent_4gpu.sh` (watchdog `scripts/_watchdog.sh` restarts it if it dies).
- **Phase 1 (global baseline)** was stopped earlier by user decision to focus compute on persistent.
- **Eval tooling is done**: `validate_checkpoint.py`, `generate_actions.py`, the open-loop replay
  (`open_loop/` + `eval_open_loop.py`), and the **sim comparison video** (`render_sim_comparison.sh`
  + MolmoBot `render_action_pair.py`). See "How to evaluate" below.
- **Phase 3** (optional aux heads) is deferred.

## GPU discipline (strict)

- **Training owns GPU 1,2,3,4.** **GPU 7 is a user's program — never touch it.** GPU 0 usually
  has ~14 GB of leaked/zombie CUDA context (from killed runs; harmless, unkillable in-container).
- **Run all eval/render/diagnostics on a spare near-0-MiB GPU — GPU 5 or 6.** Always
  `nvidia-smi --query-gpu=index,memory.used --format=csv,noheader` first and pick an empty one.
- Sim (Stage 2) needs `MUJOCO_GL=egl`. Server work (if ever) goes on a spare too.

## Environments — TWO separate venvs

1. **DiT venv (this repo)**: `/mnt/workspace/Jensen/project/hiw500-dit/.venv` — Python 3.12, torch
   2.10+cu128, lerobot fork `[multi_task_dit]`. Enter with `source env.sh` (sets Aliyun mirrors,
   HF mirror/home, `MA2_ROOT`, sidecar/split paths, `LEROBOT_VIDEO_BACKEND=pyav`, activates venv).
   Everything DiT (train / validate / generate / open-loop bundle) runs here.
2. **Sim venv**: `/mnt/workspace/Jensen/project/HIW-500/.venv` — mujoco 3.3.6 + molmo_spaces +
   gear-WBC (`olmo.eval.g1_wbc`). Only the humanoid renderer runs here. It is **incompatible** with
   the DiT venv — do not try to merge them.

DSW notes: **do not `uv sync`**; use pip + venv + Aliyun cu128, `unset PIP_CONSTRAINT`. Installing
`json_numpy` silently downgrades numpy to 1.26.4 → fix with `pip install "numpy>=2.0,<2.3"`.

## How to evaluate a checkpoint (three complementary tools)

Always `source env.sh` first; run on GPU 5/6.

1. **`scripts/validate_checkpoint.py`** — teacher-forced val metrics (feed recorded obs, compare
   immediate action). **Use `--shuffle 1` (default) + `--seed`** — an earlier bug scored only ep15's
   first frames with `shuffle=False` and reported inflated L1. This is the "best case" number.
2. **`scripts/eval_open_loop.py`** — deployment-faithful open-loop replay: `select_action` replans
   every `n_action_steps`=24 frames and executes the chunk tail (offset 0). Emits a 2D pred-vs-GT
   trace MP4 + `trajectory.npz` + `metrics.json`. Add **`--sim-bundle`** to also export the sim
   bundle. Uses the checkpoint's own saved processors (no hand-rolled min-max).
3. **`scripts/render_sim_comparison.sh <ckpt> <episode> <frames> <gpu>`** — the intuitive one:
   two side-by-side G1 humanoids in MuJoCo. Two-stage (DiT venv → bundle → sim venv). Layout
   `[MODEL open-loop | GT replay | head ; left wrist | right wrist | info+MSE]`. **MODEL** = pred
   action → EE-IK arms; **GT** = raw recorded base + **recorded joint angles** (faithful, matches
   `openloop_in_scene.py`). Example:
   `bash scripts/render_sim_comparison.sh outputs/persistent/checkpoints/200000/pretrained_model 0 0,400 6`

Rendering ~400 frames takes ~15 min (Stage 1 inference + Stage 2 sim). **Launch long jobs in the
background** (`nohup ... &`) — the harness kills foreground Bash at ~2 min. DiT stdout is
block-buffered to log files (no `-u` in the shell path), so "frame N/M" appears in bursts.

## Key evaluation finding (2026-07-18) — read before judging "the model looks bad"

The open-loop **sim looks bad on held-out episodes because of a train/val generalization gap
concentrated in EE ROTATION (wrist rpy), not any pipeline bug.** Teacher-forced physical L1:

| ep | split | EE position | EE rotation |
|---|---|---|---|
| 0/2/4 | train | 0.003–0.013 | **0.014–0.080** |
| 15 | val | 0.065 | **0.361** |

Ruled out: chunk staleness (teacher-forced vs replay differ only ~14%), input/normalization
(base/position/gripper are near-perfect teacher-forced), angle-wrapping (raw ≈ wrap-corrected L1).
The small val denoising loss (~0.0089, normalized, all dims/noise-levels) does not capture the
sampled-rotation error on unseen episodes. **For a good-looking demo, render a TRAIN episode**
(rotation error 5–27× smaller — ep0 sim MSE 0.006 vs ep15 0.18). The reference `openloop_picktrash.mp4`
looked good because its VLA was fine-tuned *including* those episodes (home-field). Improvement comes
from more training epochs, not a code fix.

## Sim renderer (`render_action_pair.py`) — lives in MolmoBot, on purpose

Stage 2 is `MolmoBot/MolmoBot/olmo/eval/g1_wbc/render_action_pair.py` (next to `openloop_in_scene.py`,
whose `World`/mosaic helpers + `ee_ik.ArmIK` it reuses) because it must import mujoco/molmo_spaces —
it cannot run in the DiT venv. It is a **generic bundle→sim renderer** (reads only the bundle; knows
nothing about the policy/dataset/server). Run it (or let the orchestrator do it):
`CUDA_VISIBLE_DEVICES=6 MUJOCO_GL=egl HIW500_SRC=.../HIW-500/src PYTHONPATH=<molmospaces>:<MolmoBot/MolmoBot> \
  <HIW-500/.venv>/bin/python -m olmo.eval.g1_wbc.render_action_pair --bundle <sim_bundle> --out <out.mp4>`.
`--freeze-base` (default OFF) zeros loco+torso-rpy for an upright arms-only view; default matches
molmoact (raw recorded base so the robot walks/leans). Both robots stay up (min_z > 0.5).

## Conventions

- **Never invent a CLAUDE.md-level fix without checking train-vs-val first** — most "the model is
  wrong" reports on this project are the rotation generalization gap above.
- The sim bundle contract (`open_loop/bundle.py` ↔ `render_action_pair.py`) is: `actions.npz`
  (`pred`/`gt` (N,21) + `gt_arm_joints` (N,14) + meta), 3 `cam_*.mp4`, `language.jsonl`. Changing one
  side needs the matching edit on the other.
- Don't run eval on GPU 1–4 (steals from training) or GPU 7 (user). Don't `pkill -f` with a pattern
  that also matches your own shell's command line (exit 143/144) — filter by `/proc/$pid/comm`.
