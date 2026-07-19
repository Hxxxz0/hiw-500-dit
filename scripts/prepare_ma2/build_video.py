#!/usr/bin/env python3
"""Build videos/ for HIW-500-MA2.

  * head  (480x1280, side-by-side STEREO) -> crop LEFT eye to 480x640, re-encode
    to H.264 on CPU (libdav1d AV1 decode + libx264 encode).  GOP=2 preserved so
    the keyframe-dense fast random seek the dataloader relies on still holds.
    (A800 are compute GPUs: no NVENC and no AV1 NVDEC, so encode/decode is CPU.)
  * left_wrist / right_wrist -> symlink to the source mp4s (zero copy, same OSS).

Many ffmpeg procs run in parallel across the 96 cores.  Head output codec is
H.264 -> pass --head-cropped to build_meta.py so info.json records codec=h264.
"""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed

import build_ma2 as B

HEAD = "observation.images.head"
WRISTS = ("observation.images.left_wrist", "observation.images.right_wrist")


def _crop_one(args):
    src, dst, threads = args
    if os.path.exists(dst):
        return f"skip {os.path.basename(dst)}"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp.mp4"
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-c:v",
        "libdav1d",
        "-i",
        src,
        "-vf",
        "crop=640:480:0:0",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-g",
        "2",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        str(threads),
        tmp,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return f"FAIL {os.path.basename(dst)}: {r.stderr.strip().splitlines()[-1] if r.stderr else '?'}"
    os.replace(tmp, dst)
    return f"ok   {os.path.basename(dst)}"


def symlink_camera(src_root, dst_root, cam):
    n = 0
    for f in glob.glob(os.path.join(src_root, "videos", cam, "chunk-*", "file-*.mp4")):
        rel = os.path.relpath(f, src_root)
        d = os.path.join(dst_root, rel)
        os.makedirs(os.path.dirname(d), exist_ok=True)
        if not os.path.lexists(d):
            os.symlink(os.path.abspath(f), d)
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=B.SRC_DEFAULT)
    ap.add_argument("--dst", default=B.DST_DEFAULT)
    ap.add_argument("--procs", type=int, default=24, help="parallel ffmpeg processes")
    ap.add_argument("--threads", type=int, default=4, help="x264 threads per process")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if not args.src or not args.dst:
        ap.error("set --src/--dst or HIW500_LEROBOT_ROOT/MA2_ROOT")

    # wrists: symlink (zero copy)
    for cam in WRISTS:
        n = symlink_camera(args.src, args.dst, cam)
        print(f"symlinked {cam}: {n} files")

    # head: crop left eye + re-encode to H.264 on CPU
    head_files = sorted(glob.glob(os.path.join(args.src, "videos", HEAD, "chunk-*", "file-*.mp4")))
    if args.limit:
        head_files = head_files[: args.limit]
    jobs = []
    for f in head_files:
        rel = os.path.relpath(f, args.src)
        jobs.append((f, os.path.join(args.dst, rel), args.threads))
    print(f"head crop jobs: {len(jobs)} x {args.procs} procs x {args.threads} threads")
    done = ok = 0
    with ProcessPoolExecutor(max_workers=args.procs) as ex:
        futs = [ex.submit(_crop_one, j) for j in jobs]
        for fu in as_completed(futs):
            done += 1
            msg = fu.result()
            ok += msg.startswith("ok") or msg.startswith("skip")
            if done % 20 == 0 or msg.startswith("FAIL"):
                print(f"[{done}/{len(jobs)}] {msg}", flush=True)
    print(f"head done: {ok}/{len(jobs)} ok")


if __name__ == "__main__":
    main()
