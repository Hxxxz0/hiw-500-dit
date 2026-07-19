"""Sim-bundle export: hand the open-loop trajectories + recorded cameras to the sim renderer.

The DiT policy runs in this project's PyTorch/LeRobot environment; the gear-WBC G1
MuJoCo renderer runs in the independent HIW-500 controller environment. This module
writes a small **self-contained bundle** that ``hiw500-render-bundle`` consumes — no
cross-environment imports or network service.

Bundle layout (``<out_dir>/``)::

    actions.npz          pred (N,21) / gt (N,21) physical actions + gt_arm_joints (N,14) recorded
                         joints + frame_indices / timestamps / replan_frames / fps / episode /
                         dim_names / checkpoint_slug / replan_interval
    cam_head.mp4         recorded head camera        (native H,W,3 uint8, H.264/yuv420p)
    cam_left_wrist.mp4   recorded left-wrist camera
    cam_right_wrist.mp4  recorded right-wrist camera
    language.jsonl       per-frame prompt / global_task / active_subtask / replan flag
"""

from __future__ import annotations

import json
import os

import numpy as np

from .render import _H264Writer
from .metrics import DIM_NAMES
from .replay import CAMERA_ORDER

SCHEMA_VERSION = 1

# camera key -> bundle mp4 filename (order-independent lookup on both sides)
_CAM_FILES = {
    "observation.images.head": "cam_head.mp4",
    "observation.images.left_wrist": "cam_left_wrist.mp4",
    "observation.images.right_wrist": "cam_right_wrist.mp4",
}


def write_sim_bundle(
    out_dir: str,
    frames: list,
    pred_traj: np.ndarray,
    gt_traj: np.ndarray,
    *,
    fps: int,
    episode: int,
    dim_names,
    checkpoint_slug: str,
    replan_interval: int,
    replan_frames,
) -> str:
    """Write the sim bundle and return ``out_dir``.

    ``frames`` (list[RawFrame], length N) supplies the recorded cameras + per-frame language;
    ``pred_traj`` / ``gt_traj`` are the aligned physical ``(N, 21)`` open-loop trajectories.
    """
    pred_traj = np.asarray(pred_traj, dtype=np.float32)
    gt_traj = np.asarray(gt_traj, dtype=np.float32)
    n = len(frames)
    if n == 0:
        raise ValueError("cannot write an empty sim bundle")
    if pred_traj.shape != (n, 21) or gt_traj.shape != (n, 21):
        raise ValueError(f"length mismatch: frames={n}, pred={pred_traj.shape}, gt={gt_traj.shape}")
    if not np.isfinite(pred_traj).all() or not np.isfinite(gt_traj).all():
        raise ValueError("pred/gt trajectories contain NaN or inf")
    if tuple(str(x) for x in dim_names) != tuple(DIM_NAMES):
        raise ValueError("dim_names do not match the versioned 21-D bundle contract")
    arm_joints = np.stack([fr.arm_joints for fr in frames]).astype(np.float32)
    if arm_joints.shape != (n, 14) or not np.isfinite(arm_joints).all():
        raise ValueError(f"gt_arm_joints must be finite (N,14), got {arm_joints.shape}")
    os.makedirs(out_dir, exist_ok=True)

    # --- recorded cameras -> one H.264 mp4 each, at native resolution ---
    for cam in CAMERA_ORDER:
        h, w = frames[0].cameras[cam].shape[:2]
        writer = _H264Writer(os.path.join(out_dir, _CAM_FILES[cam]), w, h, fps)
        try:
            for fr in frames:
                writer.write(np.ascontiguousarray(fr.cameras[cam]))
        finally:
            writer.close()

    # --- trajectories + identity ---
    np.savez(
        os.path.join(out_dir, "actions.npz"),
        schema_version=np.int32(SCHEMA_VERSION),
        pred=pred_traj,
        gt=gt_traj,
        gt_arm_joints=arm_joints,
        frame_indices=np.asarray([fr.frame_index for fr in frames], dtype=np.int32),
        timestamps=np.asarray([fr.timestamp for fr in frames], dtype=np.float32),
        replan_frames=np.asarray(replan_frames, dtype=np.int32),
        fps=np.int32(fps),
        episode=np.int32(episode),
        dim_names=np.asarray(dim_names),
        checkpoint_slug=np.str_(checkpoint_slug),
        replan_interval=np.int32(replan_interval),
    )

    with open(os.path.join(out_dir, "bundle_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "schema_version": SCHEMA_VERSION,
                "action_contract": {
                    "shape": [n, 21],
                    "dtype": "float32",
                    "dim_names": list(DIM_NAMES),
                    "ee_frame": "torso_link",
                    "ee_rotation": "intrinsic_xyz_euler_radians",
                    "gripper": "0=closed, 1=open",
                },
                "fps": int(fps),
                "episode": int(episode),
                "checkpoint_slug": checkpoint_slug,
                "camera_files": list(_CAM_FILES.values()),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
        f.write("\n")

    # --- per-frame language (sim renderer shows the active sub-task in the info panel) ---
    with open(os.path.join(out_dir, "language.jsonl"), "w", encoding="utf-8") as f:
        replan_set = set(int(x) for x in replan_frames)
        for t, fr in enumerate(frames):
            f.write(
                json.dumps(
                    {
                        "frame_index": int(fr.frame_index),
                        "timestamp": round(float(fr.timestamp), 4),
                        "prompt": fr.prompt,
                        "global_task": fr.global_task,
                        "active_subtask": fr.active_subtask,
                        "replan": t in replan_set,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    return out_dir
