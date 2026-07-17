"""Language sidecar: per-episode global task + persistent sub-task timeline.

The sidecar is precomputed once from the SOURCE dataset's ``language_persistent``
column (see ``scripts/build_lang_sidecar.py``). At train / eval time this module
loads the small ``episode_lang.parquet`` (one row per episode) and provides:

* ``global_task[episode]``            -> the episode's coarse task string (t=0 entry)
* ``compose_text(...)``               -> the fixed CLIP text templates
* ``active/next/boundary`` per frame  -> from the timeline + a frame timestamp (Phase 3)

Design notes
------------
* The *active sub-task* used for the text condition is taken from the MA2 dataset's
  own per-frame ``task`` field (identical to ``frame_contents`` over the timeline,
  and already frame-aligned), so the main text path needs only ``global_task`` here.
* ``frame_contents`` / ``parse_timeline`` are vendored verbatim from
  ``HIW-500/scripts/ma2_prep/build_ma2.py`` so we never import across repos.
* ``language_events`` is empty in the current dump: we keep a read interface but
  never synthesise pseudo-events from persistent boundaries (see build script).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np

FPS = 30


# --------------------------------------------------------------------------- #
# vendored from build_ma2.py (do NOT import across repos)
# --------------------------------------------------------------------------- #
def parse_timeline(lp_value) -> list:
    """language_persistent cell -> sorted [(timestamp, content)]; [] if absent."""
    if lp_value is None:
        return []
    try:
        entries = list(lp_value)
    except TypeError:
        return []
    out = []
    for e in entries:
        if not isinstance(e, dict):
            continue
        content = e.get("content")
        ts = e.get("timestamp")
        if content is None or ts is None:
            continue
        out.append((float(ts), str(content)))
    out.sort(key=lambda x: x[0])
    return out


def frame_contents(frame_ts, timeline: list, fallback: str) -> list:
    """For each frame timestamp, the active sub-task content (last entry ts<=frame_ts)."""
    if not timeline:
        return [fallback] * len(frame_ts)
    tl_ts = np.array([t for t, _ in timeline], dtype=np.float64)
    tl_txt = [c for _, c in timeline]
    idx = np.searchsorted(tl_ts, np.asarray(frame_ts, dtype=np.float64), side="right") - 1
    idx = np.clip(idx, 0, len(tl_txt) - 1)
    return [tl_txt[i] for i in idx]


# --------------------------------------------------------------------------- #
# fixed text templates (unambiguous, keep the sub-task intact under CLIP's 77)
# --------------------------------------------------------------------------- #
def compose_text(global_task: str, active_subtask: str | None, *, with_subtask: bool) -> str:
    """Build the CLIP text condition with the fixed templates.

    * global baseline:  ``Task: {global_task}.``
    * persistent:       ``Task: {global_task}. Current step: {active_subtask}.``

    ``with_subtask=False`` (or a dropped sub-task) yields the global template.
    """
    g = (global_task or "do the task").strip().rstrip(".")
    if not with_subtask or not active_subtask:
        return f"Task: {g}."
    s = active_subtask.strip().rstrip(".")
    return f"Task: {g}. Current step: {s}."


def truncate_global_keep_subtask(global_task: str, active_subtask: str, tokenizer, max_len: int = 77) -> str:
    """If the composed persistent string exceeds ``max_len`` CLIP tokens, shrink the
    GLOBAL prefix word-by-word (never the sub-task) until it fits. Returns text."""
    text = compose_text(global_task, active_subtask, with_subtask=True)
    if _n_tokens(text, tokenizer) <= max_len:
        return text
    words = (global_task or "do the task").split()
    while words:
        words = words[1:]  # drop from the front of the GLOBAL task only
        cand = compose_text(" ".join(words) if words else "task", active_subtask, with_subtask=True)
        if _n_tokens(cand, tokenizer) <= max_len:
            return cand
    # last resort: sub-task only
    return f"Current step: {active_subtask.strip().rstrip('.')}."


def _n_tokens(text: str, tokenizer) -> int:
    return len(tokenizer(text, add_special_tokens=True)["input_ids"])


# --------------------------------------------------------------------------- #
# loader
# --------------------------------------------------------------------------- #
@dataclass
class LangSidecar:
    """Loaded sidecar: episode -> global task (+ timeline for Phase 3)."""

    global_task: dict            # episode_index(int) -> global task str
    timeline: dict               # episode_index(int) -> list[(timestamp, subtask)]
    subtask_vocab: list          # ordered list[str] (Phase-3 classifier target space)
    subtask_to_idx: dict         # subtask str -> index

    @classmethod
    def load(cls, sidecar_dir: str) -> "LangSidecar":
        import pandas as pd

        lp_path = os.path.join(sidecar_dir, "episode_lang.parquet")
        vocab_path = os.path.join(sidecar_dir, "subtask_vocab_hiw.json")
        if not os.path.exists(lp_path):
            raise FileNotFoundError(
                f"sidecar not found: {lp_path}. Run scripts/build_lang_sidecar.py first."
            )
        df = pd.read_parquet(lp_path)
        global_task, timeline = {}, {}
        for _, r in df.iterrows():
            ep = int(r["episode_index"])
            global_task[ep] = str(r["global_task"])
            tl_raw = r["timeline"]  # stored as a JSON string for a robust parquet round-trip
            tl = json.loads(tl_raw) if isinstance(tl_raw, str) else (tl_raw if tl_raw is not None else [])
            timeline[ep] = [(float(t["timestamp"]), str(t["subtask"])) for t in tl]
        vocab = []
        if os.path.exists(vocab_path):
            with open(vocab_path) as f:
                vocab = json.load(f)
        return cls(global_task, timeline, vocab, {s: i for i, s in enumerate(vocab)})

    # -- Phase-3 per-frame targets from the GT persistent timeline ----------- #
    def next_subtask_and_boundary(self, episode: int, frame_ts: float):
        """Return (next_subtask:str|None, time_to_boundary_frames:float, boundary_valid:bool).

        ``next`` = first timeline entry strictly after the currently-active one;
        ``time_to_boundary`` = frames until that entry's timestamp; ``boundary_valid``
        is False for the last sub-task of the episode (no next boundary)."""
        tl = self.timeline.get(int(episode), [])
        if not tl:
            return None, float("nan"), False
        ts = np.array([t for t, _ in tl], dtype=np.float64)
        active_i = int(np.clip(np.searchsorted(ts, float(frame_ts), side="right") - 1, 0, len(tl) - 1))
        nxt_i = active_i + 1
        if nxt_i >= len(tl):
            return None, float("nan"), False
        ttb = (ts[nxt_i] - float(frame_ts)) * FPS
        return tl[nxt_i][1], float(ttb), True
