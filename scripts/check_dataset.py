#!/usr/bin/env python3
"""Sanity-check HIW-500-MA2 for Multi-Task DiT training.

Prints fps / features / camera_keys / a sample, and ASSERTS the invariants the
policy relies on: 21-D action, 21-D observation.state.wbc, 3 cameras at 480x640,
non-empty task string. Then demonstrates the language-conditioning wrapper
(21-D state remap + composed text) on episode 0.

Run (project venv, after building the sidecar):
  python scripts/check_dataset.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

MA2_ROOT = os.environ.get("MA2_ROOT", "")
SIDECAR_DIR = os.environ.get(
    "HIW_SIDECAR_DIR",
    os.path.join(os.path.dirname(__file__), "..", "artifacts", "lang_sidecar"),
)


def _shape(v):
    return tuple(getattr(v, "shape", ())) or type(v).__name__


def main() -> None:
    if not MA2_ROOT:
        raise SystemExit("set MA2_ROOT to the prepared HIW-500-MA2 dataset")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    print(f"loading LeRobotDataset(repo_id=HIW-500-MA2, root={MA2_ROOT}, episodes=[0,1]) ...")
    ds = LeRobotDataset("HIW-500-MA2", root=MA2_ROOT, episodes=[0, 1], video_backend="pyav")

    print("=" * 70)
    print("fps:", ds.meta.fps)
    print("num_episodes(all):", ds.meta.total_episodes, " num_frames(all):", ds.meta.total_frames)
    print("camera_keys:", ds.meta.camera_keys)
    print("features:")
    for name, ft in ds.meta.features.items():
        print(f"  {name:32s} dtype={ft.get('dtype'):8s} shape={tuple(ft.get('shape', ()))}")

    sample = ds[0]
    print("\nsample[0] keys/shapes:")
    for k, v in sample.items():
        extra = f"  = {v!r}" if k == "task" else ""
        print(f"  {k:34s} {_shape(v)}{extra}")

    # ---- assertions ----
    def dimlast(name):
        return int(tuple(ds.meta.features[name]["shape"])[-1])

    assert dimlast("action") == 21, f"action dim != 21: {ds.meta.features['action']['shape']}"
    assert "observation.state.wbc" in ds.meta.features, "missing observation.state.wbc"
    assert dimlast("observation.state.wbc") == 21, "observation.state.wbc dim != 21"
    for cam in ["observation.images.head", "observation.images.left_wrist", "observation.images.right_wrist"]:
        assert cam in ds.meta.features, f"missing camera {cam}"
        sh = tuple(ds.meta.features[cam]["shape"])
        assert 480 in sh and 640 in sh and 3 in sh, f"{cam} not 480x640x3: {sh}"
    task = sample.get("task")
    assert isinstance(task, str) and task.strip(), f"empty task: {task!r}"
    print("\n[OK] 21-D action + 21-D wbc state + 3x 480x640 cameras + non-empty task.")

    # ---- demonstrate the wrapper (state remap + composed text) ----
    if os.path.exists(os.path.join(SIDECAR_DIR, "episode_lang.parquet")):
        from lerobot_policy_hiw500_dit.data import install_language_conditioning

        ds2 = LeRobotDataset("HIW-500-MA2", root=MA2_ROOT, episodes=[0, 1], video_backend="pyav")
        install_language_conditioning(ds2, sidecar_dir=SIDECAR_DIR, mode="persistent", subtask_dropout=0.0)
        it = ds2[0]
        print("\nwrapper(persistent) sample[0]:")
        print("  observation.state shape (should be 21):", _shape(it["observation.state"]))
        print("  observation.state.wbc present? (should be popped):", "observation.state.wbc" in it)
        print("  task =", repr(it["task"]))
        ds3 = LeRobotDataset("HIW-500-MA2", root=MA2_ROOT, episodes=[0, 1], video_backend="pyav")
        install_language_conditioning(ds3, sidecar_dir=SIDECAR_DIR, mode="global")
        print("  global-mode task =", repr(ds3[0]["task"]))
        assert tuple(it["observation.state"].shape)[-1] == 21, "state remap did not yield 21-D"
        print("[OK] wrapper: 21-D state + composed templates.")
    else:
        print("\n(sidecar not built yet — run scripts/build_lang_sidecar.py to demo composed text)")

    print("\nDATASET CHECK PASSED.")


if __name__ == "__main__":
    main()
