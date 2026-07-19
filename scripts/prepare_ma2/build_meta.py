#!/usr/bin/env python3
"""Rebuild meta/ for HIW-500-MA2 after the data rewrite (build_ma2.py data).

Regenerates, for the 23->21 dim change on ``action`` and ``observation.state.wbc``
and the per-frame sub-task remap:

  * meta/stats.json     -- exact global stats (21-D for the two changed keys; the
                           rest copied from source).  Training reads THIS via
                           lerobot.load_stats() for normalization.
  * meta/tasks.parquet  -- index = sub-task string, column task_index = row pos,
                           so LeRobot's per-frame ``task`` resolves to the sub-task.
  * meta/info.json      -- action / state.wbc shape=[21] + names; head shape after
                           the stereo left-eye crop ([480,640,3]); total_tasks.
  * meta/episodes/*     -- per-episode stats for the two keys overwritten to 21-D
                           and the per-episode ``tasks`` list set to its sub-tasks.

Run AFTER `build_ma2.py data`.  Reads the *new* (21-D) data files from --dst.
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

import build_ma2 as B

STAT_KEYS = ("min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99")
Q = {"q01": 1, "q10": 10, "q50": 50, "q90": 90, "q99": 99}


def stat_dict(mat: np.ndarray, as_list: bool):
    """mat: (N,21) -> dict of per-dim stats matching LeRobot's schema."""
    mat = np.asarray(mat, dtype=np.float64)
    d = {
        "min": mat.min(0),
        "max": mat.max(0),
        "mean": mat.mean(0),
        "std": mat.std(0),
        "count": np.array([mat.shape[0]]),
    }
    for name, p in Q.items():
        d[name] = np.percentile(mat, p, axis=0)
    if as_list:
        return {k: (v.astype(np.float32).tolist() if k != "count" else [int(v[0])]) for k, v in d.items()}
    return {k: (v.astype(np.float32) if k != "count" else v.astype(np.int64)) for k, v in d.items()}


def new_names(orig_names):
    """23 feature names -> 21: drop 4 gripper, append left/right_gripper."""
    return list(orig_names[:19]) + ["left_gripper", "right_gripper"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=B.SRC_DEFAULT)
    ap.add_argument("--dst", default=B.DST_DEFAULT)
    ap.add_argument("--vocab-file", default=None)
    ap.add_argument(
        "--head-cropped",
        action="store_true",
        help="set head feature shape to [480,640,3] (stereo left-eye crop done in build_video.py)",
    )
    args = ap.parse_args()
    if not args.src or not args.dst:
        ap.error("set --src/--dst or HIW500_LEROBOT_ROOT/MA2_ROOT")
    vocab_file = args.vocab_file or os.path.join(args.dst, "meta", "subtask_vocab.json")
    vocab = json.load(open(vocab_file))
    print(f"vocab: {len(vocab)} sub-tasks")

    os.makedirs(os.path.join(args.dst, "meta"), exist_ok=True)

    # ---- scan new data: global arrays + per-episode stats + per-episode tasks ----
    files = sorted(glob.glob(os.path.join(args.dst, "data", "chunk-*", "file-*.parquet")))
    assert files, f"no rewritten data under {args.dst}/data"
    g_act, g_wbc = [], []
    ep_stat = {}  # ep -> (action_dict, wbc_dict)
    ep_tasks = {}  # ep -> [subtask strings]
    for n, f in enumerate(files):
        df = pd.read_parquet(f, columns=["episode_index", "task_index", "action", "observation.state.wbc"])
        A = np.stack(df["action"].to_numpy())
        S = np.stack(df["observation.state.wbc"].to_numpy())
        g_act.append(A.astype(np.float32))
        g_wbc.append(S.astype(np.float32))
        for ep, gi in df.groupby("episode_index", sort=False).groups.items():
            pos = df.index.get_indexer(gi)
            ep_stat[int(ep)] = (stat_dict(A[pos], False), stat_dict(S[pos], False))
            tix = pd.unique(df["task_index"].to_numpy()[pos])
            ep_tasks[int(ep)] = [vocab[i] for i in tix]
        print(f"  scanned [{n + 1}/{len(files)}] {os.path.basename(f)}", flush=True)
    G_act = np.concatenate(g_act)
    G_wbc = np.concatenate(g_wbc)
    del g_act, g_wbc
    print(f"global frames: action {G_act.shape}, wbc {G_wbc.shape}")

    # ---- stats.json ----
    stats = json.load(open(os.path.join(args.src, "meta", "stats.json")))
    stats["action"] = stat_dict(G_act, True)
    stats["observation.state.wbc"] = stat_dict(G_wbc, True)
    json.dump(stats, open(os.path.join(args.dst, "meta", "stats.json"), "w"))
    print("wrote stats.json (action/wbc 21-D)")

    # ---- tasks.parquet ----
    tdf = pd.DataFrame(
        {"task_index": np.arange(len(vocab), dtype=np.int64)}, index=pd.Index(vocab, name="task")
    )
    tdf.to_parquet(os.path.join(args.dst, "meta", "tasks.parquet"))
    print(f"wrote tasks.parquet ({len(vocab)} rows)")

    # ---- info.json ----
    info = json.load(open(os.path.join(args.src, "meta", "info.json")))
    for key in B.VEC_KEYS:
        ft = info["features"][key]
        ft["shape"] = [B.NEW_DIM]
        ft["names"] = new_names(ft["names"])
    if args.head_cropped:
        h = info["features"]["observation.images.head"]
        h["shape"] = [480, 640, 3]
        h["info"]["video.width"] = 640
        h["info"]["video.codec"] = "h264"
    info["total_tasks"] = len(vocab)
    json.dump(info, open(os.path.join(args.dst, "meta", "info.json"), "w"), indent=4)
    print(f"wrote info.json (total_tasks={len(vocab)}, head_cropped={args.head_cropped})")

    # ---- episodes parquet (preserve 2-file split; patch stats + tasks) ----
    ep_files = sorted(glob.glob(os.path.join(args.src, "meta", "episodes", "chunk-*", "file-*.parquet")))
    for f in ep_files:
        e = pd.read_parquet(f)
        eis = e["episode_index"].to_numpy()
        for col_key, slot in (("action", 0), ("observation.state.wbc", 1)):
            for sk in STAT_KEYS:
                col = f"stats/{col_key}/{sk}"
                orig = e[col].to_numpy()
                e[col] = [
                    ep_stat[int(ei)][slot][sk] if int(ei) in ep_stat else orig[k] for k, ei in enumerate(eis)
                ]
        orig_tasks = e["tasks"].to_numpy()
        e["tasks"] = [
            np.array(ep_tasks[int(ei)], dtype=object) if int(ei) in ep_tasks else orig_tasks[k]
            for k, ei in enumerate(eis)
        ]
        rel = os.path.relpath(f, args.src)
        dstf = os.path.join(args.dst, rel)
        os.makedirs(os.path.dirname(dstf), exist_ok=True)
        e.to_parquet(dstf)
        print(f"wrote {rel} ({len(e)} episodes)")

    print("meta rebuild done.")


if __name__ == "__main__":
    main()
