"""Physical pred-vs-GT action metrics for open-loop replay.

Both trajectories are in physical (un-normalized) units — prediction via the checkpoint
postprocessor, GT straight from the recorded dataset action. Errors are reported overall,
per body block, and per dimension; jerk is compared as pred vs GT second-difference
magnitude (not a bare prediction magnitude).

Gripper caveat: dims 19/20 are raw ``[0,1]`` (excluded from the action normalizer), so they
enter the physical L1/MSE on the same footing as the recorded gripper — reported separately
as the ``gripper`` block.
"""

from __future__ import annotations

import numpy as np

# Body blocks over the 21-D gear-WBC action (half-open [a, b) dim ranges).
BLOCKS = {
    "base": (0, 7),  # base vx/vy/vyaw + torso rpy + height
    "left_arm": (7, 13),  # left EE xyz + rpy
    "right_arm": (13, 19),  # right EE xyz + rpy
    "gripper": (19, 21),  # left/right gripper (raw [0,1])
}

DIM_NAMES = (
    "base_vx",
    "base_vy",
    "base_vyaw",
    "torso_roll",
    "torso_pitch",
    "torso_yaw",
    "height",
    "left_ee_x",
    "left_ee_y",
    "left_ee_z",
    "left_ee_roll",
    "left_ee_pitch",
    "left_ee_yaw",
    "right_ee_x",
    "right_ee_y",
    "right_ee_z",
    "right_ee_roll",
    "right_ee_pitch",
    "right_ee_yaw",
    "left_gripper_open",
    "right_gripper_open",
)


def compute_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    """Return a JSON-able metrics dict for aligned physical trajectories ``(N, 21)``."""
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    if pred.shape != gt.shape or pred.ndim != 2 or pred.shape[1] != 21 or pred.shape[0] == 0:
        raise ValueError(f"pred/gt must be equal non-empty (N,21) arrays, got {pred.shape} and {gt.shape}")
    if not np.isfinite(pred).all() or not np.isfinite(gt).all():
        raise ValueError("pred/gt contain NaN or inf")

    err = np.abs(pred - gt)
    sq = (pred - gt) ** 2
    out: dict = {
        "n_frames": int(pred.shape[0]),
        "action_dim": int(pred.shape[1]),
        "action_l1_phys": float(err.mean()),
        "action_mse_phys": float(sq.mean()),
        "by_block": {},
        "l1_per_dim": {},
    }
    for name, (a, b) in BLOCKS.items():
        out["by_block"][name] = {"l1": float(err[:, a:b].mean()), "mse": float(sq[:, a:b].mean())}
    for d in range(pred.shape[1]):
        name = DIM_NAMES[d] if d < len(DIM_NAMES) else f"dim_{d}"
        out["l1_per_dim"][name] = float(err[:, d].mean())

    if pred.shape[0] >= 3:  # jerk = mean |2nd time-difference|
        pred_jerk = np.abs(np.diff(pred, n=2, axis=0))
        gt_jerk = np.abs(np.diff(gt, n=2, axis=0))
        out["jerk"] = {
            "pred": float(pred_jerk.mean()),
            "gt": float(gt_jerk.mean()),
            "abs_diff": float(np.abs(pred_jerk - gt_jerk).mean()),
        }
    return out
