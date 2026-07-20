# HIW-500 DiT

Oracle persistent-language-conditioned Multi-Task DiT for offline HIW-500
experiments. The policy consumes three RGB cameras, a 21-D WBC state, and text,
then predicts a 21-D physical action chunk.

Weights: [Hzzzz001/HIW_DIT](https://modelscope.cn/models/Hzzzz001/HIW_DIT)
Optional MuJoCo/WBC renderer:
[Hxxxz0/HIW-500-controoler](https://github.com/Hxxxz0/HIW-500-controoler)

> [!IMPORTANT]
> This is an offline research policy. Persistent sub-task text is read from the
> dataset's ground-truth timeline, so it is an **oracle condition**, not an
> online planner. The repository does not provide real-robot control or safety
> systems. Evaluate in open loop and simulation before any deployment work.

## What is included

- reproducible environment for the AllenAI LeRobot fork at commit
  `24017e960c39a24fe1b6ea6248522460fa5aa4b3`;
- MA2 post-processing for an existing HIW-500 LeRobot v3 export;
- global-task and persistent-subtask training;
- checkpoint validation and action generation;
- deployment-timed open-loop dataset replay;
- versioned 21-D `sim_bundle` export for the independent controller repository.

The public [BitRobot/HIW-500](https://huggingface.co/datasets/BitRobot/HIW-500)
release is raw MCAP. This v0.1 release does **not** include the missing raw
MCAP→LeRobot conversion and therefore does not claim end-to-end reproduction
from the public raw files.

## Install

Tested with Linux, Python 3.12, CUDA 12.8, and PyTorch 2.10.

```bash
git clone https://github.com/Hxxxz0/hiw-500-dit.git
cd hiw-500-dit
bash scripts/_install_env.sh
source env.sh
python -c "import lerobot_policy_hiw500_dit; print('install OK')"
```

`_install_env.sh` uses the official PyTorch cu128 index. Override
`TORCH_INDEX_URL` for another supported PyTorch build. The normal
`pip install -e .` path is also valid when a compatible torch installation is
already present.

## Download the preview checkpoint

Install the ModelScope downloader with `python -m pip install modelscope`, then:

```python
from modelscope import snapshot_download

checkpoint = snapshot_download(
    "Hzzzz001/HIW_DIT",
    revision="v0.1.0-preview-step275000",
)
print(checkpoint)
```

The model repository stores `model.safetensors`, policy config, train config,
and the saved LeRobot pre/postprocessors. Use the saved processors; do not
reimplement normalization.

## Data contract

Prepared MA2 data is LeRobot v3 with 30 Hz episodes and:

- `observation.images.head`, `.left_wrist`, `.right_wrist`: RGB 480×640;
- `observation.state`: 29-D recorded joints;
- `observation.state.wbc`: 21-D model state;
- `action`: 21-D physical WBC action;
- native per-frame `task`: active persistent sub-task.

The 21-D state/action order is:

```text
[base_vx, base_vy, base_vyaw,
 torso_roll, torso_pitch, torso_yaw, height,
 left_ee_xyz, left_ee_rpy, right_ee_xyz, right_ee_rpy,
 left_gripper_open, right_gripper_open]
```

EE positions/rotations use the controller's calibrated `torso_link` frame,
metres, radians, and intrinsic XYZ Euler angles. Grippers are stateless:
0 closed, 1 open.

### Prepare MA2 from an existing LeRobot export

```bash
export HIW500_LEROBOT_ROOT=/path/to/HIW-500-LeRobot
export MA2_ROOT=/path/to/HIW-500-MA2

python scripts/prepare_ma2/build_ma2.py vocab --src "$HIW500_LEROBOT_ROOT" --dst "$MA2_ROOT"
python scripts/prepare_ma2/build_ma2.py data  --src "$HIW500_LEROBOT_ROOT" --dst "$MA2_ROOT"
python scripts/prepare_ma2/build_video.py --src "$HIW500_LEROBOT_ROOT" --dst "$MA2_ROOT"
python scripts/prepare_ma2/build_meta.py --src "$HIW500_LEROBOT_ROOT" --dst "$MA2_ROOT" --head-cropped
python scripts/build_lang_sidecar.py --src "$HIW500_LEROBOT_ROOT" --ma2 "$MA2_ROOT"
python scripts/check_dataset.py
```

The conversion collapses the original four trigger/squeeze event channels to
two continuous gripper-open values and assigns the active persistent sub-task
to every frame. It performs strict source/MA2 episode alignment checks.

## Train and validate

```bash
source env.sh
export MA2_ROOT=/path/to/HIW-500-MA2

# Small end-to-end training smoke; override GPUS/NPROC/STEPS as needed.
GPUS=0 NPROC=1 STEPS=20 bash scripts/train_smoke.sh

# Matched baseline and main experiments.
GPUS=0,1 NPROC=2 bash scripts/train_global.sh
GPUS=0,1 NPROC=2 bash scripts/train_persistent.sh

python scripts/validate_checkpoint.py \
  --checkpoint /path/to/pretrained_model --mode persistent
```

The persistent prompt is:

```text
Task: {global_task}. Current step: {active_subtask}.
```

The global baseline removes the `Current step` suffix. The checked-in split is
episode-level 95/5 with seed 42.

## Open-loop evaluation

Open-loop replay feeds recorded observations through the public LeRobot path:

```text
saved preprocessor → policy.select_action → saved postprocessor
```

The predicted action is never executed; the next observation always comes from
the dataset. `select_action` retains its two-frame observation queue and 24-step
action FIFO, so the policy replans every 24 frames.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/eval_open_loop.py \
  --checkpoint /path/to/pretrained_model \
  --episode -1 --frames 0,400
```

Outputs include aligned trajectories, physical-unit metrics, language, a
manifest, and an optional comparison MP4. Add `--sim-bundle` to export bundle
schema v1.

## MuJoCo comparison

Clone and install the controller repository as a sibling, then run:

```bash
CONTROLLER_ROOT=../HIW-500-controoler \
  scripts/render_sim_comparison.sh /path/to/pretrained_model -1 0,400 0
```

Stage 1 exports the versioned bundle in this environment. Stage 2 invokes
`hiw500-render-bundle` in the controller environment. There are no cross-repo
Python imports or network services.

## Bundle v1

`sim_bundle/actions.npz` contains `schema_version=1`, finite float32
`pred/gt (N,21)`, `gt_arm_joints (N,14)`, timestamps, frame indices, action
names, episode/checkpoint identity and replan timing. `bundle_manifest.json`
documents frame, rotation and gripper conventions. Three camera MP4s and
`language.jsonl` complete the bundle.

## Development

```bash
python -m pip install -e '.[dev]'
ruff check lerobot_policy_hiw500_dit scripts tests
pytest -q
```

CI covers pure contracts and synthetic bundles without requiring HIW-500 or a
GPU. Release validation additionally runs dataset checks, checkpoint metrics,
open-loop replay, and controller simulation.

## Limitations

- Persistent language is oracle ground truth and is unavailable in a real
  online setting without a separate recognizer/planner.
- The 275k preview checkpoint is an intermediate training snapshot, not a
  claimed best or final model.
- Dataset replay measures action prediction, not task success.
- The derived MA2 dataset and checkpoints are not committed to GitHub.
- No network server, real-robot adapter, safety limiter, or emergency stop is
  included.

## License

Code and released DiT weights are Apache-2.0. Dataset and upstream model
components retain their own terms; see `NOTICE` and the Hugging Face model card.
