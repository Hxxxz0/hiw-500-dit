"""Language-conditioned LeRobotDataset wrapper (+ 21-D state selection).

Two jobs, both applied by re-blessing an already-constructed ``LeRobotDataset``
into this subclass (see ``install_language_conditioning``), reusing all of
lerobot's ``make_dataset`` set-up (delta_timestamps, video backend, transforms):

1. **State selection.** MA2 ships both ``observation.state`` (29-D full joints) and
   ``observation.state.wbc`` (21-D gear-WBC). The DiT reads exactly
   ``observation.state`` and its action is 21-D WBC, so we remap the 21-D ``.wbc``
   onto ``observation.state`` — at the meta level (features + stats, so ``make_policy``
   sizes ``robot_state_dim=21`` and the normalizer uses 21-D stats) and per item
   (``item['observation.state'] = item.pop('observation.state.wbc')``). Both
   ``observation.*`` keys get the same ``n_obs_steps`` delta-stacking, so shapes match.

2. **Text condition.** Overwrite ``item['task']`` (MA2's active sub-task string) with
   the fixed template:
     * mode="global"     -> ``Task: {global_task}.``
     * mode="persistent" -> ``Task: {global_task}. Current step: {active_subtask}.``
       (with per-sample sub-task dropout falling back to the global template).

Phase 3 (optional, ``aux=True``): also attaches ``observation.aux.*`` GT targets
(next sub-task idx, time-to-boundary, boundary-valid) computed from the sidecar —
named ``observation.*`` so lerobot's ``batch_to_transition`` allowlist keeps them.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import av
import torch

from .lang_sidecar import LangSidecar, compose_text

try:  # real base when lerobot is installed (always true in the project venv)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.video_utils import FrameTimestampError
except Exception:  # pragma: no cover
    LeRobotDataset = object  # type: ignore
    FrameTimestampError = ValueError  # type: ignore

WBC_KEY = "observation.state.wbc"
STATE_KEY = "observation.state"
_MAX_ITEM_RETRIES = 8  # sporadic per-frame video-decode / timestamp errors -> retry a neighbor


def _to_int(x) -> int:
    if torch.is_tensor(x):
        return int(x.flatten()[0].item())
    return int(x)


def _to_float(x) -> float:
    if torch.is_tensor(x):
        return float(x.flatten()[-1].item())
    return float(x)


@dataclass
class _LCState:
    sidecar: LangSidecar
    mode: str  # "global" | "persistent"
    subtask_dropout: float  # prob of dropping the sub-task in persistent mode
    aux: bool  # Phase 3: attach observation.aux.* targets
    boundary_delta_frames: int
    state_remap_from: str | None  # e.g. "observation.state.wbc" -> observation.state, or None


class LanguageConditionedDataset(LeRobotDataset):
    """LeRobotDataset that selects the 21-D WBC state and rewrites ``item['task']``."""

    _lc: _LCState

    def _robust_getitem(self, idx):
        """Retry nearby frames from the same episode on known video errors only.

        The returned item may be a neighbor, so callers must use the returned
        frame metadata rather than assuming it still represents ``idx``. We
        never sample another episode: doing so can leak validation episodes into
        training and can misalign a sim bundle's cameras, actions, and joints.
        """
        n = len(self)
        idx = int(idx)
        target_ep = _to_int(self.hf_dataset[idx]["episode_index"])
        candidates = [idx]
        distance = 1
        while len(candidates) < _MAX_ITEM_RETRIES and (idx - distance >= 0 or idx + distance < n):
            for candidate in (idx - distance, idx + distance):
                if 0 <= candidate < n and _to_int(self.hf_dataset[candidate]["episode_index"]) == target_ep:
                    candidates.append(candidate)
                    if len(candidates) >= _MAX_ITEM_RETRIES:
                        break
            distance += 1
        last_error = None
        for candidate in candidates:
            try:
                return super().__getitem__(candidate)
            except (FrameTimestampError, av.FFmpegError) as exc:
                last_error = exc
        if last_error is not None:
            raise last_error
        raise RuntimeError(f"no retry candidates available for dataset index {idx}")

    def __getitem__(self, idx):
        item = self._robust_getitem(idx)
        lc = self._lc

        # (1) 21-D state selection
        if lc.state_remap_from and lc.state_remap_from in item:
            item[STATE_KEY] = item.pop(lc.state_remap_from)

        # (2) text condition
        if lc.mode == "native":
            return item  # keep MA2's native active sub-task string in item["task"]

        ep = _to_int(item["episode_index"])
        active = item.get("task")  # MA2 native active sub-task string
        global_task = lc.sidecar.global_task.get(ep, active or "do the task")
        if lc.mode == "global":
            item["task"] = compose_text(global_task, None, with_subtask=False)
        else:  # persistent
            use_sub = not (lc.subtask_dropout > 0.0 and random.random() < lc.subtask_dropout)
            item["task"] = compose_text(global_task, active, with_subtask=use_sub)
            if lc.aux:
                self._attach_aux(item, ep)
        return item

    def _attach_aux(self, item, ep: int) -> None:
        lc = self._lc
        ts = _to_float(item["timestamp"])
        nxt, ttb, valid = lc.sidecar.next_subtask_and_boundary(ep, ts)
        nxt_idx = lc.sidecar.subtask_to_idx.get(nxt, -100) if nxt is not None else -100
        boundary_target = float(valid and 0.0 <= ttb <= lc.boundary_delta_frames)
        item["observation.aux.next_subtask"] = torch.tensor(nxt_idx, dtype=torch.long)
        item["observation.aux.time_to_boundary"] = torch.tensor(ttb if valid else 0.0, dtype=torch.float32)
        item["observation.aux.boundary_valid"] = torch.tensor(float(valid), dtype=torch.float32)
        item["observation.aux.boundary_target"] = torch.tensor(boundary_target, dtype=torch.float32)


def _remap_state_in_meta(dataset, state_key: str) -> None:
    """Make ``observation.state`` be the ``state_key`` (21-D) at the meta level so
    make_policy sizes robot_state_dim from it and the normalizer uses its stats."""
    feats = dataset.meta.features  # -> dataset.meta.info.features (live dict)
    stats = dataset.meta.stats
    if state_key in feats and state_key != STATE_KEY:
        feats[STATE_KEY] = dict(feats[state_key])
        del feats[state_key]
        if isinstance(stats, dict) and state_key in stats:
            stats[STATE_KEY] = stats[state_key]
            del stats[state_key]


def install_language_conditioning(
    dataset,
    *,
    sidecar_dir: str,
    mode: str = "persistent",
    subtask_dropout: float = 0.1,
    aux: bool = False,
    boundary_delta_frames: int = 24,
    state_key: str = WBC_KEY,
) -> "LanguageConditionedDataset":
    """Re-bless an already-built ``LeRobotDataset`` into ``LanguageConditionedDataset``,
    fix the meta so ``observation.state`` is the 21-D WBC state, and install the text
    conditioning. Reuses all of lerobot's dataset construction; only ``__getitem__``
    is extended."""
    if LeRobotDataset is object:  # pragma: no cover
        raise RuntimeError("lerobot is not importable; cannot install language conditioning.")
    if mode not in ("native", "global", "persistent"):
        raise ValueError(f"mode must be 'native', 'global' or 'persistent', got {mode!r}")

    state_remap_from = None
    if state_key and state_key != STATE_KEY:
        _remap_state_in_meta(dataset, state_key)
        state_remap_from = state_key

    # native mode (Phase 0) needs no sidecar; only global/persistent/aux do.
    need_sidecar = mode in ("global", "persistent") or aux
    sidecar = LangSidecar.load(sidecar_dir) if need_sidecar else LangSidecar({}, {}, [], {})
    dataset.__class__ = LanguageConditionedDataset
    dataset._lc = _LCState(
        sidecar=sidecar,
        mode=mode,
        subtask_dropout=float(subtask_dropout),
        aux=bool(aux),
        boundary_delta_frames=int(boundary_delta_frames),
        state_remap_from=state_remap_from,
    )
    return dataset
