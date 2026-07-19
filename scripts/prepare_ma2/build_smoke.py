#!/usr/bin/env python3
"""Carve a tiny self-contained smoke dataset from HIW-500-MA2 for a 1/4-GPU
training smoke test while the full head-crop is still running.

Episodes 0..N-1 occupy a CONTIGUOUS prefix of data/chunk-000/file-000.parquet
(global index [0 : dataset_to_index(ep N-1)]), and all reference head video
files that are already cropped.  So the subset is:

  * data/chunk-000/file-000.parquet  = first `frames` rows (prefix; index,
    episode_index, frame_index, task_index already correct as a 0-based prefix).
  * meta/episodes/chunk-000/file-000.parquet = the N episode rows (their stored
    dataset_from/to_index + per-video chunk/file indices + from/to timestamps are
    preserved -- the crop is frame-1:1 so timestamps still resolve).
  * meta/{stats.json,tasks.parquet,subtask_vocab.json} copied verbatim (global
    21-D stats == identical normalization to the full run -> smoke validates the
    REAL stats).
  * meta/info.json copied with totals fixed and the dropped language_* features
    removed.
  * videos/<key> -> symlink to the full dataset's videos dir (cpfs supports
    symlinks; loader only opens the few referenced, already-cropped files).

Also (re)writes the FULL dataset info.json to drop language_* from features
(the data rewrite removed those columns; info must match).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil

import pandas as pd

DROP_FEATURES = ("language_persistent", "language_events")


def fix_full_info(full_root: str):
    p = os.path.join(full_root, "meta", "info.json")
    info = json.load(open(p))
    changed = False
    for k in DROP_FEATURES:
        if k in info["features"]:
            del info["features"][k]
            changed = True
    if changed:
        json.dump(info, open(p, "w"), indent=4)
    print(f"full info.json: dropped language_* = {changed}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", default=os.environ.get("MA2_ROOT", ""))
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=16)
    args = ap.parse_args()
    if not args.full:
        ap.error("set --full or MA2_ROOT")

    fix_full_info(args.full)

    N = args.episodes
    os.makedirs(os.path.join(args.out, "meta", "episodes", "chunk-000"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "data", "chunk-000"), exist_ok=True)

    # ---- episodes meta subset (first N, sorted) ----
    epf = sorted(glob.glob(os.path.join(args.full, "meta", "episodes", "chunk-*", "file-*.parquet")))[0]
    e = pd.read_parquet(epf).sort_values("episode_index").reset_index(drop=True)
    sub = e.iloc[:N].copy()
    assert list(sub["episode_index"]) == list(range(N)), "episodes not a 0..N-1 prefix"
    assert (sub["data/file_index"] == 0).all() and (sub["data/chunk_index"] == 0).all()
    n_frames = int(sub["dataset_to_index"].iloc[-1])
    assert int(sub["dataset_from_index"].iloc[0]) == 0
    sub["meta/episodes/chunk_index"] = 0
    sub["meta/episodes/file_index"] = 0
    sub.to_parquet(os.path.join(args.out, "meta", "episodes", "chunk-000", "file-000.parquet"))
    print(f"episodes subset: {N} eps, {n_frames} frames")

    # ---- data prefix ----
    df = pd.read_parquet(os.path.join(args.full, "data", "chunk-000", "file-000.parquet"))
    pref = df.iloc[:n_frames].copy()
    assert list(pref["episode_index"].unique()) == list(range(N)), pref["episode_index"].unique()[:5]
    assert int(pref["index"].iloc[0]) == 0 and int(pref["index"].iloc[-1]) == n_frames - 1
    pref.to_parquet(os.path.join(args.out, "data", "chunk-000", "file-000.parquet"), index=False)
    print(f"data prefix: {len(pref)} rows, cols={list(pref.columns)}")

    # ---- copy small meta verbatim ----
    for fn in ("stats.json", "tasks.parquet", "subtask_vocab.json"):
        src = os.path.join(args.full, "meta", fn)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(args.out, "meta", fn))

    # ---- info.json: fix totals + drop language_* ----
    info = json.load(open(os.path.join(args.full, "meta", "info.json")))
    for k in DROP_FEATURES:
        info["features"].pop(k, None)
    info["total_episodes"] = N
    info["total_frames"] = n_frames
    info["splits"] = {"train": f"0:{N}"}
    json.dump(info, open(os.path.join(args.out, "meta", "info.json"), "w"), indent=4)
    print(f"info.json: total_episodes={N} total_frames={n_frames}")

    # ---- videos: symlink each key dir to the full dataset ----
    vroot = os.path.join(args.out, "videos")
    os.makedirs(vroot, exist_ok=True)
    for key in info["features"]:
        if info["features"][key].get("dtype") == "video":
            link = os.path.join(vroot, key)
            tgt = os.path.abspath(os.path.join(args.full, "videos", key))
            if os.path.lexists(link):
                os.remove(link)
            os.symlink(tgt, link)
            print(f"videos/{key} -> {tgt}")

    print("\nsmoke dataset ready at", args.out)


if __name__ == "__main__":
    main()
