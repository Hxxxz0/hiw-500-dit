#!/usr/bin/env python3
"""Offline validation of a trained checkpoint on the fixed val split.

Loads a checkpoint's ``pretrained_model/`` (policy + processors), builds the val
dataset with the SAME language-conditioning wrapper used in training, and reports:
  * val diffusion loss (policy.forward)
  * action MSE / L1 (physical units, un-normalized via meta stats)
  * per-block errors: base(0:7) / left_arm(7:13) / right_arm(13:19) / gripper(19:21)
  * action delta (jerk) error
  * errors grouped by global task and by current sub-task

Run (project venv, after a checkpoint exists):
  python scripts/validate_checkpoint.py \
    --checkpoint outputs/persistent/checkpoints/last/pretrained_model \
    --mode persistent --max-batches 50
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

MA2_ROOT = os.environ.get("MA2_ROOT", "/mnt/workspace/Jensen/dataset/HIW-500-MA2")
SIDECAR_DIR = os.environ.get("HIW_SIDECAR_DIR", os.path.join(os.path.dirname(__file__), "..", "artifacts", "lang_sidecar"))
SPLIT = os.environ.get("HIW_SPLIT", os.path.join(os.path.dirname(__file__), "..", "artifacts", "split", "train_val_split.json"))

BLOCKS = {"base": (0, 7), "left_arm": (7, 13), "right_arm": (13, 19), "gripper": (19, 21)}


def _minmax_unnorm(x_norm: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    # lerobot MIN_MAX maps to [-1, 1]: x_norm = 2*(x-lo)/(hi-lo) - 1
    span = np.where((hi - lo) > 1e-8, hi - lo, 1.0)
    return (x_norm + 1.0) * 0.5 * span + lo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="path to .../pretrained_model")
    ap.add_argument("--mode", default="persistent", choices=["native", "global", "persistent"])
    ap.add_argument("--max-batches", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--role", default="val", choices=["val", "train"],
                    help="which split to evaluate on (train = check if the model has learned/memorized)")
    ap.add_argument("--val-episodes", type=int, default=0, help="cap #episodes (0=all)")
    ap.add_argument("--shuffle", type=int, default=1,
                    help="1=shuffle frames (representative across episodes); 0=sequential "
                         "(WARNING: sequential + few batches only scores the start of the first "
                         "episode -> biased, unrepresentative error)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None, help="write metrics json here")
    args = ap.parse_args()

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    from lerobot.utils.constants import ACTION
    from lerobot_policy_hiw500_dit.data import install_language_conditioning
    from lerobot_policy_hiw500_dit.data.lang_sidecar import LangSidecar, frame_contents

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = os.path.abspath(args.checkpoint)

    with open(SPLIT) as f:
        val_eps = sorted(int(e) for e in json.load(f)[args.role])
    if args.val_episodes:
        # spread the cap across the split (not just the lowest-index episodes)
        step = max(1, len(val_eps) // args.val_episodes)
        val_eps = val_eps[::step][: args.val_episodes]
    print(f"{args.role} episodes: {len(val_eps)}")

    cfg_policy = PreTrainedConfig.from_pretrained(ckpt)
    cfg_policy.pretrained_path = ckpt

    meta = LeRobotDatasetMetadata("HIW-500-MA2", root=MA2_ROOT)
    dts = resolve_delta_timestamps(cfg_policy, meta)
    val_ds = LeRobotDataset("HIW-500-MA2", root=MA2_ROOT, episodes=val_eps,
                            delta_timestamps=dts, video_backend="pyav", tolerance_s=0.02)
    install_language_conditioning(val_ds, sidecar_dir=SIDECAR_DIR, mode=args.mode, subtask_dropout=0.0)

    policy = make_policy(cfg=cfg_policy, ds_meta=val_ds.meta)
    policy.eval()
    pre, post = make_pre_post_processors(
        policy_cfg=cfg_policy, pretrained_path=ckpt,
        preprocessor_overrides={"device_processor": {"device": device}},
    )

    n_obs = cfg_policy.n_obs_steps
    n_act = cfg_policy.n_action_steps
    start = n_obs - 1
    act_stats = val_ds.meta.stats["action"]
    lo = np.asarray(act_stats["min"], np.float32)
    hi = np.asarray(act_stats["max"], np.float32)

    sidecar = LangSidecar.load(SIDECAR_DIR)

    gen = torch.Generator().manual_seed(args.seed)
    loader = torch.utils.data.DataLoader(
        val_ds, batch_size=args.batch_size, num_workers=args.num_workers,
        shuffle=bool(args.shuffle), generator=gen, pin_memory=(device == "cuda"),
    )

    agg = collections.defaultdict(float)
    n_seen = 0
    by_global = collections.defaultdict(lambda: [0.0, 0])
    by_subtask = collections.defaultdict(lambda: [0.0, 0])
    losses = []

    for bi, batch in enumerate(loader):
        if bi >= args.max_batches:
            break
        for cam in val_ds.meta.camera_keys:
            if cam in batch and batch[cam].dtype == torch.uint8:
                batch[cam] = batch[cam].to(torch.float32) / 255.0
        eps = batch["episode_index"].flatten().tolist()
        tss = batch["timestamp"].flatten().tolist()

        pb = pre(batch)
        with torch.no_grad():
            loss, _ = policy.forward(dict(pb))
            losses.append(float(loss))
            pred = policy._generate_actions(policy._prepare_batch(dict(pb)))  # (B, n_act, 21) normalized
        gt = pb[ACTION][:, start:start + n_act]                                # (B, n_act, 21) normalized

        pn = pred.detach().float().cpu().numpy()
        gn = gt.detach().float().cpu().numpy()
        pp = _minmax_unnorm(pn, lo, hi)
        gp = _minmax_unnorm(gn, lo, hi)
        err = np.abs(pp - gp)                     # (B, n_act, 21)

        agg["mse"] += float(((pp - gp) ** 2).mean()) * len(pn)
        agg["l1"] += float(err.mean()) * len(pn)
        for name, (a, b) in BLOCKS.items():
            agg[f"l1_{name}"] += float(err[:, :, a:b].mean()) * len(pn)
        # jerk = 2nd diff along time of the predicted chunk
        agg["jerk"] += float(np.abs(np.diff(pp, n=2, axis=1)).mean()) * len(pn)
        n_seen += len(pn)

        per_sample = err.mean(axis=(1, 2))       # (B,)
        for i, ep in enumerate(eps):
            g = sidecar.global_task.get(int(ep), "?")
            sub = frame_contents([tss[i]], sidecar.timeline.get(int(ep), []), g)[0]
            by_global[g][0] += float(per_sample[i]); by_global[g][1] += 1
            by_subtask[sub][0] += float(per_sample[i]); by_subtask[sub][1] += 1

    report = {
        "checkpoint": ckpt,
        "mode": args.mode,
        "n_val_episodes": len(val_eps),
        "n_frames_scored": n_seen,
        "val_diffusion_loss": float(np.mean(losses)) if losses else None,
        "action_mse_phys": agg["mse"] / max(n_seen, 1),
        "action_l1_phys": agg["l1"] / max(n_seen, 1),
        "jerk_phys": agg["jerk"] / max(n_seen, 1),
        **{f"l1_{k}": agg[f"l1_{k}"] / max(n_seen, 1) for k in BLOCKS},
        "by_global_task": {g: v[0] / max(v[1], 1) for g, v in sorted(by_global.items())},
        "by_current_subtask": {s: v[0] / max(v[1], 1) for s, v in sorted(by_subtask.items(), key=lambda kv: -kv[1][1])[:25]},
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    out = args.out or os.path.join(os.path.dirname(ckpt.rstrip("/")), "val_metrics.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
