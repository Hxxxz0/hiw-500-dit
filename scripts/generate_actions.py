#!/usr/bin/env python3
"""Offline action generation for one episode: tiled INDEPENDENT teacher-forced chunks vs GT.

Loads a checkpoint, tiles an episode into non-overlapping n_action_steps windows,
predicts a (n_action_steps, 21) chunk INDEPENDENTLY at each window (teacher-forced from
the recorded observation — NOT a deployment rollout; no feedback), concatenates into a
full predicted trajectory, compares to the recorded (GT) actions, saves arrays (.npz) and
a per-dimension pred-vs-GT plot (.png). No robot, no server.
For a deployment-faithful open-loop rollout + comparison video, use scripts/eval_open_loop.py.

Run:
  python scripts/generate_actions.py \
    --checkpoint outputs/persistent/checkpoints/last/pretrained_model \
    --mode persistent --episode <val_ep> --out outputs/persistent/gen_ep.npz
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

MA2_ROOT = os.environ.get("MA2_ROOT", "/mnt/workspace/Jensen/dataset/HIW-500-MA2")
SIDECAR_DIR = os.environ.get("HIW_SIDECAR_DIR", os.path.join(os.path.dirname(__file__), "..", "artifacts", "lang_sidecar"))
SPLIT = os.environ.get("HIW_SPLIT", os.path.join(os.path.dirname(__file__), "..", "artifacts", "split", "train_val_split.json"))

DIM_NAMES = (["base_vx", "base_vy", "base_vyaw", "torso_r", "torso_p", "torso_y", "height"]
             + [f"L_ee{i}" for i in range(6)] + [f"R_ee{i}" for i in range(6)]
             + ["L_grip", "R_grip"])


def _minmax_unnorm(x, lo, hi):
    span = np.where((hi - lo) > 1e-8, hi - lo, 1.0)
    return (x + 1.0) * 0.5 * span + lo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--mode", default="persistent", choices=["native", "global", "persistent"])
    ap.add_argument("--episode", type=int, default=-1, help="-1 = first val episode")
    ap.add_argument("--stride", type=int, default=0, help="0 = n_action_steps (non-overlapping)")
    ap.add_argument("--max-frames", type=int, default=1500)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    from lerobot.utils.constants import ACTION
    from lerobot_policy_hiw500_dit.data import install_language_conditioning

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = os.path.abspath(args.checkpoint)

    ep = args.episode
    if ep < 0:
        with open(SPLIT) as f:
            ep = sorted(int(e) for e in json.load(f)["val"])[0]
    print(f"episode {ep}")

    cfg_policy = PreTrainedConfig.from_pretrained(ckpt)
    cfg_policy.pretrained_path = ckpt
    meta = LeRobotDatasetMetadata("HIW-500-MA2", root=MA2_ROOT)
    dts = resolve_delta_timestamps(cfg_policy, meta)
    ds = LeRobotDataset("HIW-500-MA2", root=MA2_ROOT, episodes=[ep], delta_timestamps=dts,
                        video_backend="pyav", tolerance_s=0.02)
    install_language_conditioning(ds, sidecar_dir=SIDECAR_DIR, mode=args.mode, subtask_dropout=0.0)

    policy = make_policy(cfg=cfg_policy, ds_meta=ds.meta)
    policy.eval()
    pre, _ = make_pre_post_processors(
        policy_cfg=cfg_policy, pretrained_path=ckpt,
        preprocessor_overrides={"device_processor": {"device": device}},
    )

    n_obs, n_act = cfg_policy.n_obs_steps, cfg_policy.n_action_steps
    start = n_obs - 1
    stride = args.stride or n_act
    act_stats = ds.meta.stats["action"]
    lo = np.asarray(act_stats["min"], np.float32)
    hi = np.asarray(act_stats["max"], np.float32)

    from torch.utils.data import default_collate

    preds, gts = [], []
    length = min(len(ds), args.max_frames)
    for t in range(0, length - n_act, stride):
        item = ds[t]
        for cam in ds.meta.camera_keys:
            if cam in item and item[cam].dtype == torch.uint8:
                item[cam] = item[cam].to(torch.float32) / 255.0
        batch = default_collate([item])
        pb = pre(batch)
        with torch.no_grad():
            pred = policy._generate_actions(policy._prepare_batch(dict(pb)))  # (1,n_act,21) norm
        gt = pb[ACTION][:, start:start + n_act]                                # (1,n_act,21) norm
        preds.append(_minmax_unnorm(pred[0].float().cpu().numpy(), lo, hi))
        gts.append(_minmax_unnorm(gt[0].float().cpu().numpy(), lo, hi))

    pred_traj = np.concatenate(preds, axis=0)   # (T,21)
    gt_traj = np.concatenate(gts, axis=0)       # (T,21)
    mse = float(((pred_traj - gt_traj) ** 2).mean())
    l1 = float(np.abs(pred_traj - gt_traj).mean())
    print(f"tiled {len(preds)} chunks -> {pred_traj.shape[0]} frames  MSE={mse:.5f}  L1={l1:.5f}")

    out = args.out or os.path.join(os.path.dirname(ckpt.rstrip("/")), f"gen_ep{ep}.npz")
    np.savez(out, pred=pred_traj, gt=gt_traj, episode=ep, mse=mse, l1=l1, dim_names=np.array(DIM_NAMES))
    print(f"wrote {out}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(7, 3, figsize=(16, 18), sharex=True)
        for d in range(21):
            axr = axes[d // 3][d % 3]
            axr.plot(gt_traj[:, d], label="GT", lw=1.2)
            axr.plot(pred_traj[:, d], label="pred", lw=1.0, alpha=0.8)
            axr.set_title(DIM_NAMES[d], fontsize=8)
        axes[0][0].legend(fontsize=7)
        fig.suptitle(f"ep{ep} [{args.mode}] pred vs GT  MSE={mse:.4f} L1={l1:.4f}")
        png = out.replace(".npz", ".png")
        fig.tight_layout()
        fig.savefig(png, dpi=90)
        print(f"wrote {png}")
    except Exception as exc:
        print(f"(plot skipped: {exc})")


if __name__ == "__main__":
    main()
