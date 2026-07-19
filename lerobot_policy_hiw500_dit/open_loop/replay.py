"""Recorded-observation source for open-loop dataset replay.

Builds a single-episode ``LeRobotDataset`` **without ``delta_timestamps``** (one frame
per item — the 2-frame history is rebuilt inside ``select_action``'s own queue), reuses
the project's :func:`install_language_conditioning` for the exact 21-D WBC state remap
and the oracle persistent text, and yields one :class:`RawFrame` per frame with both a
model-ready observation dict and render-ready ``uint8`` camera images.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import torch

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.constants import ACTION

from ..data import install_language_conditioning
from ..data.lang_sidecar import LangSidecar, frame_contents

# Camera order MUST match training / the checkpoint contract — never rely on dict order.
CAMERA_ORDER = (
    "observation.images.head",
    "observation.images.left_wrist",
    "observation.images.right_wrist",
)
REPO_ID = "HIW-500-MA2"


def _returned_dataset_position(ds, requested_position: int, item: dict, radius: int = 8) -> int:
    """Resolve a returned global frame id back to this episode subset's row position."""
    source_index = int(np.asarray(item["index"]).reshape(-1)[0])
    start = max(0, requested_position - radius)
    stop = min(len(ds), requested_position + radius + 1)
    for position in range(start, stop):
        candidate_index = int(np.asarray(ds.hf_dataset[position]["index"]).reshape(-1)[0])
        if candidate_index == source_index:
            return position
    raise RuntimeError(
        f"returned frame index {source_index} was not found near subset position {requested_position}"
    )


@dataclass
class RawFrame:
    """One recorded frame: model-ready observation + render-ready cameras + GT + language."""

    episode_index: int
    frame_index: int  # episode-relative recorded frame index
    timestamp: float
    observation: dict  # policy input_keys (tensors) + "task" (str) — fed to the saved preprocessor
    cameras: dict  # camera key -> (H, W, 3) uint8 RGB, for the comparison video
    gt_action: np.ndarray  # (action_dim,) physical ground-truth action
    arm_joints: np.ndarray  # (14,) recorded arm joint angles (left 7 + right 7), for faithful GT sim replay
    global_task: str
    active_subtask: str
    prompt: str  # composed CLIP text actually given to the model (== observation["task"])


def _chw_to_hwc_uint8(t: torch.Tensor) -> np.ndarray:
    """(C, H, W) float[0,1] or uint8 tensor -> contiguous (H, W, 3) uint8 array."""
    a = t.detach().cpu() if torch.is_tensor(t) else torch.as_tensor(t)
    if a.dtype == torch.uint8:
        arr = a.permute(1, 2, 0).numpy()
    else:
        arr = (a.clamp(0, 1) * 255.0).round().to(torch.uint8).permute(1, 2, 0).numpy()
    return np.ascontiguousarray(arr)


def build_replay_dataset(
    ma2_root: str,
    episode: int,
    sidecar_dir: str,
    *,
    mode: str = "persistent",
    tolerance_s: float = 0.02,
    video_backend: str = "pyav",
) -> tuple[LeRobotDataset, LangSidecar]:
    """Single-episode replay dataset (no delta_timestamps) + loaded language sidecar.

    ``install_language_conditioning`` remaps the 21-D ``observation.state.wbc`` onto
    ``observation.state`` (meta + per item) and composes the fixed text template, exactly
    as in training — so the model sees an identical contract.
    """
    ds = LeRobotDataset(
        REPO_ID, root=ma2_root, episodes=[episode], video_backend=video_backend, tolerance_s=tolerance_s
    )
    install_language_conditioning(ds, sidecar_dir=sidecar_dir, mode=mode, subtask_dropout=0.0)
    sidecar = LangSidecar.load(sidecar_dir)
    return ds, sidecar


def iter_frames(
    ds: LeRobotDataset,
    sidecar: LangSidecar,
    input_keys: list[str],
    *,
    start: int = 0,
    end: int | None = None,
) -> Iterator[RawFrame]:
    """Yield :class:`RawFrame` for episode-relative frames ``[start, end)``.

    ``input_keys`` are the policy's ``config.input_features`` keys (3 cameras + 21-D state).
    """
    n = len(ds)
    end = n if end is None else min(int(end), n)
    for i in range(int(start), end):
        item = ds[i]  # language-conditioned item: observation.state is 21-D, item["task"] is composed text

        missing = [k for k in input_keys if k not in item]
        if missing:
            raise KeyError(f"frame {i}: dataset item missing policy input keys: {missing}")

        cameras = {cam: _chw_to_hwc_uint8(item[cam]) for cam in CAMERA_ORDER}
        observation = {k: item[k] for k in input_keys}
        observation["task"] = item["task"]

        # The wrapper remaps observation.state -> 21-D WBC, but the sim's faithful GT replay
        # needs the recorded 14 arm joint angles. Read the raw 29-D observation.state from the
        # underlying hf_dataset (a stored column, no video decode) — ARM_SLICE = [15:29], matching
        # hiw500.config (STATE_DIM=29, left 7 + right 7). The returned ``index`` is a global
        # frame id, so resolve it back to a local row near ``i`` after any neighbor retry.
        returned_position = _returned_dataset_position(ds, i, item)
        raw_state = np.asarray(
            ds.hf_dataset[returned_position]["observation.state"], dtype=np.float32
        ).reshape(-1)
        arm_joints = raw_state[15:29].copy()

        ep = int(np.asarray(item["episode_index"]).reshape(-1)[0])
        ts = float(np.asarray(item["timestamp"]).reshape(-1)[0])
        global_task = sidecar.global_task.get(ep, "do the task")
        active_subtask = frame_contents([ts], sidecar.timeline.get(ep, []), global_task)[0]

        yield RawFrame(
            episode_index=ep,
            frame_index=int(np.asarray(item["frame_index"]).reshape(-1)[0]),
            timestamp=ts,
            observation=observation,
            cameras=cameras,
            gt_action=np.asarray(item[ACTION], dtype=np.float32).reshape(-1),
            arm_joints=arm_joints,
            global_task=global_task,
            active_subtask=active_subtask,
            prompt=str(item["task"]),
        )
