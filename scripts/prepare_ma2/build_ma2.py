#!/usr/bin/env python3
"""Build the MolmoAct2 fine-tuning dataset (HIW-500-MA2) from HIW-500-LeRobot.

Transforms applied (LeRobot v3.0 -> v3.0, in place schema-compatible):

  1. Gripper latch -> continuous open/close. The 4 raw gripper channels
     ``[l_trigger, l_squeeze, r_trigger, r_squeeze]`` (dims 19:23 of both
     ``action`` and ``observation.state.wbc``) are a *stateful event latch*
     (trigger falling-edge = CLOSE, squeeze rising-edge = OPEN, holds between
     events, starts OPEN -- validated frame-by-frame against the wrist videos,
     see HIW-500/README.md "Gripper signal" and ISSUE_gripper_trigger_semantics.md).
     We reconstruct a per-hand continuous opening in {0.0 closed, 1.0 open} and
     replace the 4 channels with 2 ``[left_open, right_open]``  =>  23 -> 21 dims.

  2. Per-frame sub-task instruction. ``language_persistent`` is an episode-level
     timeline of ``{content, timestamp}`` sub-task labels (repeated on every
     frame). We bucket each frame by its ``timestamp`` to the active sub-task,
     remap ``task_index`` to a global sub-task vocabulary, and (in build_meta.py)
     rebuild ``meta/tasks.parquet`` so LeRobot's native per-frame ``task`` string
     becomes the sub-task -- no training-code change needed.

Stage 1 (``vocab``) scans ``language_persistent`` to build the global sub-task
vocabulary.  Stage 2 (``data``) rewrites the data parquet files in parallel.

Latch thresholds mirror HIW-500/src/hiw500/config.py (TRIGGER_TH=5.0, SQUEEZE_TH=0.5)
and the algorithm mirrors hiw500/action_map.py:_latch_closed.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

SRC_DEFAULT = os.environ.get("HIW500_LEROBOT_ROOT", "")
DST_DEFAULT = os.environ.get("MA2_ROOT", "")

FPS = 30
GRIPPER = slice(19, 23)  # [l_trig, l_sqz, r_trig, r_sqz] in the raw 23-D vector
NON_GRIPPER = slice(0, 19)  # 7 pivot + 6 left_ee + 6 right_ee
TRIGGER_TH = 5.0
SQUEEZE_TH = 0.5
RAW_DIM = 23
NEW_DIM = 21

# Channels that change dimensionality (23 -> 21):
VEC_KEYS = ("action", "observation.state.wbc")


# --------------------------------------------------------------------------- #
# gripper latch reconstruction  (per hand, whole episode)
# --------------------------------------------------------------------------- #
def _open_state(trigger: np.ndarray, squeeze: np.ndarray) -> np.ndarray:
    """Per-frame jaw opening for one hand: 1.0 = open, 0.0 = closed.

    Mirrors hiw500.action_map._latch_closed (inverted to 'open'):
      * trigger falling-edge pulse (crosses below TRIGGER_TH) -> CLOSE,
      * squeeze rising-edge pulse  (crosses above SQUEEZE_TH) -> OPEN,
      * latch holds between events, starts OPEN.
    """
    close_evt = np.concatenate(([False], np.diff((trigger < TRIGGER_TH).astype(int)) == 1))
    open_evt = np.concatenate(([False], np.diff((squeeze > SQUEEZE_TH).astype(int)) == 1))
    out = np.empty(len(trigger), dtype=np.float32)
    closed = False
    for i in range(len(trigger)):
        if close_evt[i]:
            closed = True
        if open_evt[i]:
            closed = False
        out[i] = 0.0 if closed else 1.0
    return out


def convert_vec_episode(mat: np.ndarray) -> np.ndarray:
    """(T,23) raw -> (T,21): keep dims 0:19, replace 4 gripper -> 2 [left,right] open."""
    mat = np.asarray(mat, dtype=np.float32)
    g = mat[:, GRIPPER]  # [l_trig, l_sqz, r_trig, r_sqz]
    left = _open_state(g[:, 0], g[:, 1])
    right = _open_state(g[:, 2], g[:, 3])
    return np.concatenate([mat[:, NON_GRIPPER], left[:, None], right[:, None]], axis=1).astype(np.float32)


# --------------------------------------------------------------------------- #
# sub-task timeline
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


def frame_contents(frame_ts: np.ndarray, timeline: list, fallback: str) -> list:
    """For each frame timestamp, the active sub-task content (last entry with ts<=frame_ts)."""
    if not timeline:
        return [fallback] * len(frame_ts)
    tl_ts = np.array([t for t, _ in timeline], dtype=np.float64)
    tl_txt = [c for _, c in timeline]
    # idx of last entry with tl_ts <= frame_ts; clamp to 0 (before first entry -> first entry)
    idx = np.searchsorted(tl_ts, np.asarray(frame_ts, dtype=np.float64), side="right") - 1
    idx = np.clip(idx, 0, len(tl_txt) - 1)
    return [tl_txt[i] for i in idx]


# --------------------------------------------------------------------------- #
# vocab pass
# --------------------------------------------------------------------------- #
def _vocab_one(args):
    src_file, idx2coarse = args
    df = pd.read_parquet(src_file, columns=["episode_index", "task_index", "language_persistent"])
    found = set()
    for _, g in df.groupby("episode_index", sort=False):
        tl = parse_timeline(g["language_persistent"].iloc[0])
        if tl:
            found.update(c for _, c in tl)
        else:
            found.add(idx2coarse.get(int(g["task_index"].iloc[0]), "do the task"))
    return found


def build_vocab(src: str, workers: int) -> list:
    files = sorted_data_files(src)
    idx2coarse = load_coarse_tasks(src)
    vocab = set()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for s in ex.map(_vocab_one, [(f, idx2coarse) for f in files]):
            vocab.update(s)
    return sorted(vocab)


# --------------------------------------------------------------------------- #
# data rewrite pass
# --------------------------------------------------------------------------- #
def _rewrite_one(args):
    src_file, dst_file, content2idx, idx2coarse = args
    if os.path.exists(dst_file):
        return f"skip {os.path.basename(dst_file)}"
    df = pd.read_parquet(src_file)
    new_action = np.empty(len(df), dtype=object)
    new_wbc = np.empty(len(df), dtype=object)
    new_task = np.empty(len(df), dtype=np.int64)

    a_raw = df["action"].to_numpy()
    s_raw = df["observation.state.wbc"].to_numpy()
    ts_all = df["timestamp"].to_numpy()

    for _, g in df.groupby("episode_index", sort=False):
        pos = g.index.to_numpy()
        A = np.stack([np.asarray(x, np.float32) for x in a_raw[pos]])
        S = np.stack([np.asarray(x, np.float32) for x in s_raw[pos]])
        A21 = convert_vec_episode(A)
        S21 = convert_vec_episode(S)
        for k, p in enumerate(pos):
            new_action[p] = A21[k]
            new_wbc[p] = S21[k]
        coarse = idx2coarse.get(int(g["task_index"].iloc[0]), "do the task")
        contents = frame_contents(ts_all[pos], parse_timeline(g["language_persistent"].iloc[0]), coarse)
        for k, p in enumerate(pos):
            new_task[p] = content2idx[contents[k]]

    out = df.copy()
    out["action"] = new_action
    out["observation.state.wbc"] = new_wbc
    out["task_index"] = new_task
    out = out.drop(columns=[c for c in ("language_persistent", "language_events") if c in out.columns])

    os.makedirs(os.path.dirname(dst_file), exist_ok=True)
    tmp = dst_file + ".tmp"
    out.to_parquet(tmp, index=False)
    os.replace(tmp, dst_file)
    return f"ok   {os.path.basename(dst_file)}  rows={len(df)}"


def rewrite_data(src: str, dst: str, vocab: list, workers: int):
    content2idx = {c: i for i, c in enumerate(vocab)}
    idx2coarse = load_coarse_tasks(src)
    files = sorted_data_files(src)
    jobs = []
    for f in files:
        rel = os.path.relpath(f, src)
        jobs.append((f, os.path.join(dst, rel), content2idx, idx2coarse))
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_rewrite_one, j) for j in jobs]
        for fu in as_completed(futs):
            done += 1
            print(f"[{done}/{len(jobs)}] {fu.result()}", flush=True)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def sorted_data_files(root: str) -> list:
    import glob

    return sorted(glob.glob(os.path.join(root, "data", "chunk-*", "file-*.parquet")))


def load_coarse_tasks(root: str) -> dict:
    """task_index -> coarse task string, from meta/tasks.parquet (index=task str)."""
    t = pd.read_parquet(os.path.join(root, "meta", "tasks.parquet"))
    return {int(r.task_index): str(idx) for idx, r in t.iterrows()}


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["vocab", "data"])
    ap.add_argument("--src", default=SRC_DEFAULT)
    ap.add_argument("--dst", default=DST_DEFAULT)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--vocab-file", default=None, help="path to write/read vocab json")
    ap.add_argument("--limit", type=int, default=0, help="process only first N data files (debug)")
    args = ap.parse_args()
    if not args.src or not args.dst:
        ap.error("set --src/--dst or HIW500_LEROBOT_ROOT/MA2_ROOT")

    vocab_file = args.vocab_file or os.path.join(args.dst, "meta", "subtask_vocab.json")

    if args.stage == "vocab":
        vocab = build_vocab(args.src, args.workers)
        os.makedirs(os.path.dirname(vocab_file), exist_ok=True)
        with open(vocab_file, "w") as f:
            json.dump(vocab, f, ensure_ascii=False, indent=2)
        print(f"vocab: {len(vocab)} sub-tasks -> {vocab_file}")
        print("sample:", vocab[:10])
        return

    if args.stage == "data":
        with open(vocab_file) as f:
            vocab = json.load(f)
        print(f"loaded vocab: {len(vocab)} sub-tasks")
        if args.limit:
            # debug: temporarily shrink by monkeypatching the file list
            orig = sorted_data_files
            globals()["sorted_data_files"] = lambda root, _o=orig, _n=args.limit: _o(root)[:_n]
        rewrite_data(args.src, args.dst, vocab, args.workers)


if __name__ == "__main__":
    main()
