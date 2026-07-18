"""Sim-bundle export: hand the open-loop trajectories + recorded cameras to the sim renderer.

The DiT policy runs in this project's venv (torch cu128 / lerobot fork); the gear-WBC G1
MuJoCo renderer runs in the separate HIW-500 venv (mujoco 3.3.6 + molmo_spaces). The two
environments cannot be merged, so this module writes a small **self-contained bundle** to
disk that the sim-side ``render_action_pair.py`` consumes — no cross-venv import, no server.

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
from .replay import CAMERA_ORDER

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
    if not (pred_traj.shape[0] == gt_traj.shape[0] == n):
        raise ValueError(f"length mismatch: frames={n}, pred={pred_traj.shape}, gt={gt_traj.shape}")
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
        pred=pred_traj,
        gt=gt_traj,
        gt_arm_joints=np.stack([fr.arm_joints for fr in frames]).astype(np.float32),  # (N,14) recorded joints
        frame_indices=np.asarray([fr.frame_index for fr in frames], dtype=np.int32),
        timestamps=np.asarray([fr.timestamp for fr in frames], dtype=np.float32),
        replan_frames=np.asarray(replan_frames, dtype=np.int32),
        fps=np.int32(fps),
        episode=np.int32(episode),
        dim_names=np.asarray(dim_names),
        checkpoint_slug=np.str_(checkpoint_slug),
        replan_interval=np.int32(replan_interval),
    )

    # --- per-frame language (sim renderer shows the active sub-task in the info panel) ---
    with open(os.path.join(out_dir, "language.jsonl"), "w") as f:
        replan_set = set(int(x) for x in replan_frames)
        for t, fr in enumerate(frames):
            f.write(json.dumps({
                "frame_index": int(fr.frame_index),
                "timestamp": round(float(fr.timestamp), 4),
                "prompt": fr.prompt,
                "global_task": fr.global_task,
                "active_subtask": fr.active_subtask,
                "replan": t in replan_set,
            }, ensure_ascii=False) + "\n")

    return out_dir
