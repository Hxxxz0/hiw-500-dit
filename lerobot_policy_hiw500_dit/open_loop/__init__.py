"""Open-loop (dataset-replay) evaluation for the HIW-500 Multi-Task DiT.

This subpackage feeds *recorded* HIW-500-MA2 observations to a trained checkpoint,
one frame at a time, through the **public** policy API (saved preprocessor →
``select_action`` → saved postprocessor), and compares the predicted 21-D gear-WBC
action against the recorded ground truth. Predicted actions are **never executed** —
the next observation is always the recorded one (true open loop). No simulator, no
WBC controller, no success-rate evaluation.

Temporal semantics = ``observation_replay`` (deployment-faithful): ``select_action``
keeps a 2-frame observation queue and a ``n_action_steps`` action FIFO, so the model
re-plans only every ``n_action_steps`` frames (0.8 s @ 30 Hz) and executes the tail
of its own chunk in between. Each frame yields exactly one physical action aligned to
GT at the same frame (offset 0).

Public pieces:
* ``build_replay_dataset`` / ``iter_frames`` / ``RawFrame`` — the recorded-observation source.
* ``OpenLoopRunner`` — checkpoint loading + per-frame prediction via public API only.
* ``compute_metrics`` — physical pred-vs-GT errors (overall / per body block / per dim / jerk).
* ``render_comparison`` — synchronized 3-camera + action-trace comparison MP4 (H.264/yuv420p).
* ``write_sim_bundle`` — export trajectories + recorded cameras for the sim-side G1 renderer.
"""

from .bundle import write_sim_bundle
from .metrics import BLOCKS, DIM_NAMES, compute_metrics
from .replay import CAMERA_ORDER, RawFrame, build_replay_dataset, iter_frames
from .runner import OpenLoopRunner

__all__ = [
    "BLOCKS",
    "DIM_NAMES",
    "CAMERA_ORDER",
    "RawFrame",
    "OpenLoopRunner",
    "build_replay_dataset",
    "iter_frames",
    "compute_metrics",
    "render_comparison",
    "write_sim_bundle",
]


def render_comparison(*args, **kwargs):
    """Lazy proxy to :func:`.render.render_comparison` (defers the matplotlib/av import)."""
    from .render import render_comparison as _impl

    return _impl(*args, **kwargs)
