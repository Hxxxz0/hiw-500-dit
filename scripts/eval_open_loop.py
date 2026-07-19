#!/usr/bin/env python3
"""Open-loop (dataset-replay) comparison-video evaluation for the HIW-500 DiT.

Feeds recorded HIW-500-MA2 observations of one episode to a checkpoint, one frame at a
time, through the public path (saved preprocessor -> select_action -> saved postprocessor),
and compares the predicted 21-D gear-WBC action to the recorded ground truth. Predicted
actions are NEVER executed (true open loop). No simulator, no WBC, no success metric.

Writes, under ``outputs/open_loop/<ckpt-slug>/episode-<NNNNNN>/``:
  comparison.mp4   synchronized 3-camera + GT-vs-pred action-trace video (H.264/yuv420p)
  trajectory.npz   pred/gt physical trajectories, frame indices, timestamps, replan frames
  metrics.json     overall / per-block / per-dim L1 & MSE + pred-vs-GT jerk
  manifest.json    checkpoint/episode identity, temporal mode, oracle-language provenance, contract
  language.jsonl   per-frame prompt / global task / active subtask / replan flag

Run (project venv; GPU0 so it never touches GPU1-4 training):
  export MA2_ROOT=... HIW_SIDECAR_DIR=$PWD/artifacts/lang_sidecar HIW_SPLIT=$PWD/artifacts/split/train_val_split.json \
         HF_HOME=/path/to/huggingface-cache LEROBOT_VIDEO_BACKEND=pyav
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/eval_open_loop.py \
    --checkpoint outputs/persistent/checkpoints/175000/pretrained_model --episode -1 --frames 0,400
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

MA2_ROOT = os.environ.get("MA2_ROOT", "")
SIDECAR_DIR = os.environ.get(
    "HIW_SIDECAR_DIR", os.path.join(os.path.dirname(__file__), "..", "artifacts", "lang_sidecar")
)
SPLIT = os.environ.get(
    "HIW_SPLIT", os.path.join(os.path.dirname(__file__), "..", "artifacts", "split", "train_val_split.json")
)


def _ckpt_slug(checkpoint: str) -> str:
    """`.../<run>/checkpoints/<step>/pretrained_model` -> `<run>-<step>`; else a sanitized tail."""
    parts = os.path.abspath(checkpoint).rstrip("/").split(os.sep)
    if "checkpoints" in parts:
        i = parts.index("checkpoints")
        run = parts[i - 1] if i >= 1 else "run"
        step = parts[i + 1] if i + 1 < len(parts) else "step"
        return f"{run}-{step}"
    return "_".join(parts[-2:]).replace(os.sep, "_")


def _parse_frames(spec: str | None) -> tuple[int, int | None]:
    if not spec:
        return 0, None
    a, b = spec.split(",")
    return int(a), int(b)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="path to a .../pretrained_model checkpoint dir")
    ap.add_argument("--episode", type=int, default=-1, help="episode index; -1 = first val-split episode")
    ap.add_argument(
        "--frames", default=None, help="episode-relative 'start,end' (end exclusive); default = whole episode"
    )
    ap.add_argument("--max-frames", type=int, default=800, help="safety cap on rendered frames (0 = no cap)")
    ap.add_argument("--mode", default="persistent", choices=["native", "global", "persistent"])
    ap.add_argument("--fps", type=int, default=0, help="video fps; 0 = dataset fps")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-video", action="store_true", help="skip the 2D-lanes MP4 (metrics/arrays only)")
    ap.add_argument(
        "--sim-bundle",
        action="store_true",
        help="also export sim_bundle/ (actions.npz + 3 recorded-camera mp4s + language.jsonl) "
        "for the independent hiw500-render-bundle controller command",
    )
    ap.add_argument(
        "--out", default=None, help="output dir (default outputs/open_loop/<slug>/episode-<NNNNNN>/)"
    )
    args = ap.parse_args()
    if not MA2_ROOT:
        ap.error("set MA2_ROOT to the prepared HIW-500-MA2 dataset")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    from lerobot_policy_hiw500_dit.open_loop import (
        OpenLoopRunner,
        build_replay_dataset,
        compute_metrics,
        iter_frames,
        render_comparison,
        write_sim_bundle,
    )
    from lerobot_policy_hiw500_dit.open_loop.metrics import DIM_NAMES
    from lerobot_policy_hiw500_dit.open_loop.replay import CAMERA_ORDER

    checkpoint = os.path.abspath(args.checkpoint)
    episode = args.episode
    if episode < 0:
        with open(SPLIT) as f:
            episode = sorted(int(e) for e in json.load(f)["val"])[0]

    out_dir = args.out or os.path.join(
        os.path.dirname(__file__),
        "..",
        "outputs",
        "open_loop",
        _ckpt_slug(checkpoint),
        f"episode-{episode:06d}",
    )
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    print(
        f"[eval_open_loop] checkpoint={checkpoint}\n  episode={episode} mode={args.mode} device={args.device} out={out_dir}"
    )

    ds, sidecar = build_replay_dataset(MA2_ROOT, episode, SIDECAR_DIR, mode=args.mode)
    runner = OpenLoopRunner.load(checkpoint, device=args.device, ds_meta=ds.meta)
    fps = args.fps or int(round(ds.meta.fps))

    start, end = _parse_frames(args.frames)
    if end is None:
        end = len(ds)
    if args.max_frames and (end - start) > args.max_frames:
        print(
            f"  frame span {end - start} > --max-frames {args.max_frames}; truncating to [{start},{start + args.max_frames})"
        )
        end = start + args.max_frames

    runner.reset()
    frames, preds, gts, lang = [], [], [], []
    for step_idx, fr in enumerate(iter_frames(ds, sidecar, runner.input_keys, start=start, end=end)):
        preds.append(runner.predict(fr.observation))
        gts.append(fr.gt_action)
        frames.append(fr)
        lang.append(
            {
                "frame_index": fr.frame_index,
                "timestamp": round(fr.timestamp, 4),
                "prompt": fr.prompt,
                "global_task": fr.global_task,
                "active_subtask": fr.active_subtask,
                "replan": runner.is_replan_frame(step_idx),
            }
        )
        if step_idx == 0 or (step_idx + 1) % 50 == 0:
            print(f"  frame {step_idx + 1}/{end - start}")

    pred_traj = np.stack(preds).astype(np.float32)
    gt_traj = np.stack(gts).astype(np.float32)
    frame_indices = np.asarray([fr.frame_index for fr in frames], dtype=np.int32)
    timestamps = np.asarray([fr.timestamp for fr in frames], dtype=np.float32)
    replan_frames = np.asarray([i for i in range(len(frames)) if runner.is_replan_frame(i)], dtype=np.int32)

    metrics = compute_metrics(pred_traj, gt_traj)
    metrics.update(
        {
            "checkpoint": checkpoint,
            "episode": int(episode),
            "frames": [int(start), int(end)],
            "mode": args.mode,
        }
    )
    print(
        json.dumps(
            {k: metrics[k] for k in ("n_frames", "action_l1_phys", "action_mse_phys", "by_block")}, indent=2
        )
    )

    np.savez(
        os.path.join(out_dir, "trajectory.npz"),
        pred=pred_traj,
        gt=gt_traj,
        frame_indices=frame_indices,
        timestamps=timestamps,
        replan_frames=replan_frames,
        dim_names=np.array(DIM_NAMES),
    )
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out_dir, "language.jsonl"), "w") as f:
        for row in lang:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "checkpoint": checkpoint,
        "checkpoint_slug": _ckpt_slug(checkpoint),
        "dataset": {"repo_id": "HIW-500-MA2", "root": MA2_ROOT},
        "episode": int(episode),
        "frames": [int(start), int(end)],
        "n_frames": int(len(frames)),
        "seed": int(args.seed),
        "device": args.device,
        "temporal_mode": "observation_replay",
        "replan_interval_frames": int(runner.n_action_steps),
        "action_offset": 0,
        "language_mode": args.mode,
        "language_source": "oracle_persistent_sidecar" if args.mode == "persistent" else args.mode,
        "normalization_source": "checkpoint_processors",
        "camera_order": list(CAMERA_ORDER),
        "action_dim": int(pred_traj.shape[1]),
        "dim_names": list(DIM_NAMES),
        "fps": int(fps),
        "video": None
        if args.no_video
        else {"file": "comparison.mp4", "codec": "libx264", "pixel_format": "yuv420p", "size": [1920, 1080]},
        "note": (
            "Open-loop dataset replay: predicted actions are NOT executed; observations are always "
            "the recorded ones. Persistent language is the dataset's GT timeline (oracle), NOT online "
            "sub-task inference. No simulator / WBC / success-rate evaluation."
        ),
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    if args.sim_bundle:
        bundle_dir = os.path.join(out_dir, "sim_bundle")
        print(f"  exporting sim bundle -> {bundle_dir}")
        write_sim_bundle(
            bundle_dir,
            frames,
            pred_traj,
            gt_traj,
            fps=fps,
            episode=int(episode),
            dim_names=DIM_NAMES,
            checkpoint_slug=_ckpt_slug(checkpoint),
            replan_interval=int(runner.n_action_steps),
            replan_frames=replan_frames,
        )
        print(f"  wrote {bundle_dir} (actions.npz + bundle_manifest.json + 3 cam mp4s + language.jsonl)")

    if not args.no_video:
        print("  rendering comparison.mp4 ...")
        video = render_comparison(
            frames,
            pred_traj,
            gt_traj,
            out_path=os.path.join(out_dir, "comparison.mp4"),
            fps=fps,
            n_action_steps=runner.n_action_steps,
            title=f"{_ckpt_slug(checkpoint)} [{args.mode}] vs GT",
        )
        print(f"  wrote {video}")

    print(f"[eval_open_loop] done -> {out_dir}")


if __name__ == "__main__":
    main()
