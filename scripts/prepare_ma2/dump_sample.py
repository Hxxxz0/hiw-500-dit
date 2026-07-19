#!/usr/bin/env python3
"""Human-review sample: dump ONE episode's training input/output for sign-off
BEFORE the large-scale run is trusted.

Shows, for a single episode, side-by-side SOURCE (raw 23-D + language_persistent)
vs DERIVED (21-D + remapped task_index):

  * gripper latch -> continuous: every flip point of left/right "open", with the
    raw 4-ch [l_trig,l_sqz,r_trig,r_sqz] values around it, so the latch can be
    eyeballed against intent.
  * per-frame sub-task instruction: the raw language_persistent timeline, and the
    DERIVED task_index resolved through the vocab -- printed at each transition so
    you can see the instruction track time.
  * the 21-D action / state.wbc layout with named slices at a few sample frames.
  * the 3 camera frames (head cropped 640x480, left/right wrist) at one frame, so
    the visual input is what the policy actually trains on.

Writes everything to <dst>/_review/ : report.md + frame PNGs.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess

import numpy as np
import pandas as pd

import build_ma2 as B

LAYOUT = [
    ("base_vel[vx,vy,vyaw]", slice(0, 3)),
    ("torso_rpy", slice(3, 6)),
    ("height", slice(6, 7)),
    ("left_ee_6d", slice(7, 13)),
    ("right_ee_6d", slice(13, 19)),
    ("left_gripper(open)", slice(19, 20)),
    ("right_gripper(open)", slice(20, 21)),
]


def fmt_vec(v):
    return "[" + ", ".join(f"{x:+.3f}" for x in np.asarray(v, np.float32)) + "]"


def labelled(v):
    v = np.asarray(v, np.float32)
    return "\n".join(f"      {name:22s} {fmt_vec(v[sl])}" for name, sl in LAYOUT)


def extract_frame(video, frame_idx, out_png, decoder=None):
    cmd = ["ffmpeg", "-y", "-v", "error"]
    if decoder:
        cmd += ["-c:v", decoder]
    cmd += ["-i", video, "-vf", f"select=eq(n\\,{frame_idx})", "-frames:v", "1", "-update", "1", out_png]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=B.SRC_DEFAULT)
    ap.add_argument("--dst", default=B.DST_DEFAULT)
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--file", default="chunk-000/file-000.parquet")
    args = ap.parse_args()
    if not args.src or not args.dst:
        ap.error("set --src/--dst or HIW500_LEROBOT_ROOT/MA2_ROOT")

    review = os.path.join(args.dst, "_review")
    os.makedirs(review, exist_ok=True)
    vocab = json.load(open(os.path.join(args.dst, "meta", "subtask_vocab.json")))
    idx2coarse = B.load_coarse_tasks(args.src)

    src = pd.read_parquet(os.path.join(args.src, "data", args.file))
    dst = pd.read_parquet(os.path.join(args.dst, "data", args.file))
    s = src[src.episode_index == args.episode].reset_index(drop=True)
    d = dst[dst.episode_index == args.episode].reset_index(drop=True)
    assert len(s) == len(d), (len(s), len(d))
    T = len(s)

    A_raw = np.stack([np.asarray(x, np.float32) for x in s["action"].to_numpy()])
    S_raw = np.stack([np.asarray(x, np.float32) for x in s["observation.state.wbc"].to_numpy()])
    A_new = np.stack([np.asarray(x, np.float32) for x in d["action"].to_numpy()])
    S_new = np.stack([np.asarray(x, np.float32) for x in d["observation.state.wbc"].to_numpy()])
    ts = s["timestamp"].to_numpy()
    new_tix = d["task_index"].to_numpy()

    coarse = idx2coarse.get(int(s["task_index"].iloc[0]), "do the task")
    timeline = B.parse_timeline(s["language_persistent"].iloc[0])
    resolved = B.frame_contents(ts, timeline, coarse)

    L = []
    P = L.append
    P(f"# HIW-500-MA2 sample review  (episode {args.episode}, file {args.file})\n")
    P(f"- frames: **{T}**  duration: **{ts[-1] - ts[0]:.1f}s** @ ~{(T - 1) / (ts[-1] - ts[0]):.1f} fps")
    P(f"- coarse task (orig task_index {int(s['task_index'].iloc[0])}): **{coarse}**")
    P(f"- action: SRC {A_raw.shape[1]}-D  ->  DST {A_new.shape[1]}-D")
    P(f"- state.wbc: SRC {S_raw.shape[1]}-D  ->  DST {S_new.shape[1]}-D")
    P(f"- vocab: {len(vocab)} sub-tasks\n")

    # ---- sub-task timeline (raw) ----
    P("## 1. Sub-task timeline (raw `language_persistent`)\n")
    P("| # | timestamp(s) | content |")
    P("|--:|--:|---|")
    for i, (t, c) in enumerate(timeline):
        P(f"| {i} | {t:.2f} | {c} |")
    P("")

    # ---- resolved per-frame instruction transitions ----
    P("## 2. Per-frame instruction (DERIVED `task_index` -> vocab) — transitions\n")
    P("Each row = a frame where the instruction changes. `derived` is what training sees.\n")
    P("| frame | timestamp(s) | derived task_index | derived instruction | resolved-from-timeline | match |")
    P("|--:|--:|--:|---|---|:--:|")
    prev = None
    mism = 0
    for i in range(T):
        cur = int(new_tix[i])
        if cur != prev:
            di = vocab[cur]
            rs = resolved[i]
            ok = "✅" if di == rs else "❌"
            if di != rs:
                mism += 1
            P(f"| {i} | {ts[i]:.2f} | {cur} | {di} | {rs} | {ok} |")
            prev = cur
    P(f"\n→ instruction transitions: derived↔timeline mismatches = **{mism}**\n")

    # ---- gripper latch verification ----
    P("## 3. Gripper latch → continuous open  (verify against intent)\n")
    P(
        "Raw 4-ch = `[l_trig, l_sqz, r_trig, r_sqz]` (trig rest≈10, falling<5⇒CLOSE; "
        "sqz rest≈0, rising>0.5⇒OPEN; start OPEN). Derived = `[left_open, right_open]` "
        "∈{0,1}. Rows = every flip of either hand (action stream).\n"
    )
    g_raw = A_raw[:, B.GRIPPER]
    left_open = A_new[:, 19]
    right_open = A_new[:, 20]
    flips = [0] + [
        i for i in range(1, T) if left_open[i] != left_open[i - 1] or right_open[i] != right_open[i - 1]
    ]
    P("| frame | t(s) | raw[l_trig,l_sqz,r_trig,r_sqz] | left_open | right_open |")
    P("|--:|--:|---|:--:|:--:|")
    for i in flips[:60]:
        P(f"| {i} | {ts[i]:.2f} | {fmt_vec(g_raw[i])} | {left_open[i]:.0f} | {right_open[i]:.0f} |")
    P(
        f"\n→ total gripper flips in episode: left+right = **{len(flips) - 1}** "
        f"(left starts {left_open[0]:.0f}, right starts {right_open[0]:.0f}; 1=open,0=closed)\n"
    )

    # consistency: derived state.wbc gripper should equal derived action gripper? (state vs action differ)
    P(
        f"- state.wbc gripper start: left={S_new[0, 19]:.0f} right={S_new[0, 20]:.0f}  "
        f"(state & action are independent streams; both reconstructed identically)\n"
    )

    # ---- sample frames: full 21-D action/state ----
    P("## 4. Full 21-D vectors at sample frames\n")
    sample_idx = sorted(set([0, T // 4, T // 2, 3 * T // 4, T - 1] + flips[1:4]))
    for i in sample_idx:
        P(f"### frame {i}  t={ts[i]:.2f}s  instruction=“{vocab[int(new_tix[i])]}”")
        P("```")
        P("  ACTION (21-D):")
        P(labelled(A_new[i]))
        P("  STATE.wbc (21-D):")
        P(labelled(S_new[i]))
        P("```")
    P("")

    # ---- camera frames ----
    P("## 5. Camera input at one frame\n")
    cam_frame = flips[1] if len(flips) > 1 else T // 2
    P(f"Frame {cam_frame} (t={ts[cam_frame]:.2f}s), instruction “{vocab[int(new_tix[cam_frame])]}”.\n")
    cams = {
        "head_cropped_640x480": (
            os.path.join(
                args.dst, "videos", "observation.images.head", args.file.replace(".parquet", ".mp4")
            ),
            None,
        ),
        "left_wrist": (
            os.path.join(
                args.src, "videos", "observation.images.left_wrist", args.file.replace(".parquet", ".mp4")
            ),
            "libdav1d",
        ),
        "right_wrist": (
            os.path.join(
                args.src, "videos", "observation.images.right_wrist", args.file.replace(".parquet", ".mp4")
            ),
            "libdav1d",
        ),
        "head_RAW_stereo_1280x480": (
            os.path.join(
                args.src, "videos", "observation.images.head", args.file.replace(".parquet", ".mp4")
            ),
            "libdav1d",
        ),
    }
    for name, (video, dec) in cams.items():
        out = os.path.join(review, f"ep{args.episode}_f{cam_frame}_{name}.png")
        if os.path.exists(video):
            ok = extract_frame(video, cam_frame, out, dec)
            P(f"- **{name}**: `{os.path.basename(out)}`  ({'ok' if ok else 'FAILED'})  src=`{video}`")
        else:
            P(f"- **{name}**: video missing (`{video}`)")
    P("")

    report = os.path.join(review, f"report_ep{args.episode}.md")
    open(report, "w").write("\n".join(L))
    print("wrote", report)
    print("PNGs in", review)


if __name__ == "__main__":
    main()
