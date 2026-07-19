#!/usr/bin/env python3
"""Head-to-head action-prediction comparison: hiw500-dit vs the MolmoAct2-HIW500 VLA.

Feeds the SAME HIW-500-MA2 val-episode observations to three models and scores each
against the SAME ground-truth action in identical physical units:

  * molmobot     - MolmoAct2-HIW500 step25000 VLA, served at --molmobot-url /act
                   (7B, DROID-pretrained + HIW-500 fine-tuned). Native instruction =
                   raw active persistent sub-task string. Returns (15,21) physical.
  * dit_persist  - our Multi-Task DiT, persistent text "Task: {g}. Current step: {s}."
  * dit_global   - our Multi-Task DiT, global text  "Task: {g}."

Both DiT checkpoints are un-normalized (min-max) to physical; the VLA server already
returns physical actions in the MA2 action scale (verified: norm_stats.action_stats
min/max == MA2 meta/stats action min/max). GT comes from the recorded MA2 action.

Alignment: MA2 obs at frame t -> each model predicts a chunk starting at t. We compare
pred[:K] to GT[t:t+K] for K in {1, 8}, per body block.

CAVEAT (reported, not hidden): step25000 was fine-tuned on HIW-500-MA2 and almost
certainly trained on these val episodes, so the VLA has a train-set/home-field
advantage; the DiT is being tested on genuinely held-out episodes.

Run (hiw500-dit venv, VLA server already up on :8300):
  export MA2_ROOT=... HIW_SIDECAR_DIR=... HIW_SPLIT=... HF_HOME=... LEROBOT_VIDEO_BACKEND=pyav
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/compare_vs_molmobot.py \
    --dit-persistent outputs/persistent/checkpoints/last/pretrained_model \
    --dit-global     outputs/global/checkpoints/last/pretrained_model \
    --val-episodes 6 --frames-per-ep 12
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

MA2_ROOT = os.environ.get("MA2_ROOT", "")
SIDECAR_DIR = os.environ.get(
    "HIW_SIDECAR_DIR", os.path.join(os.path.dirname(__file__), "..", "artifacts", "lang_sidecar")
)
SPLIT = os.environ.get(
    "HIW_SPLIT", os.path.join(os.path.dirname(__file__), "..", "artifacts", "split", "train_val_split.json")
)

BLOCKS = {"base": (0, 7), "left_arm": (7, 13), "right_arm": (13, 19), "gripper": (19, 21)}
CAM_HEAD = "observation.images.head"
CAM_LW = "observation.images.left_wrist"
CAM_RW = "observation.images.right_wrist"


def _minmax_unnorm(x_norm, lo, hi):
    span = np.where((hi - lo) > 1e-8, hi - lo, 1.0)
    return (x_norm + 1.0) * 0.5 * span + lo


def _to_hwc_uint8(t: torch.Tensor) -> np.ndarray:
    """(C,H,W) float[0,1] or uint8 -> (H,W,3) uint8."""
    a = t.detach().cpu()
    if a.ndim == 4:  # (n_obs,C,H,W) -> last obs frame
        a = a[-1]
    if a.dtype == torch.uint8:
        arr = a.permute(1, 2, 0).numpy()
    else:
        arr = (a.clamp(0, 1) * 255.0).round().permute(1, 2, 0).numpy().astype(np.uint8)
    return np.ascontiguousarray(arr)


def _last(t: torch.Tensor) -> torch.Tensor:
    return t[-1] if t.ndim >= 2 and t.shape[0] <= 8 else t  # (n_obs,D)->(D,)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dit-persistent", required=True)
    ap.add_argument("--dit-global", default=None)
    ap.add_argument("--molmobot-url", default="http://localhost:8300/act")
    ap.add_argument("--val-episodes", type=int, default=6)
    ap.add_argument("--frames-per-ep", type=int, default=12)
    ap.add_argument("--ks", default="1,8", help="comma list of horizons to score")
    ap.add_argument("--num-steps", type=int, default=10, help="VLA flow-matching steps")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if not MA2_ROOT:
        ap.error("set MA2_ROOT to the prepared HIW-500-MA2 dataset")

    import requests
    import json_numpy

    json_numpy.patch()

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    from lerobot.utils.constants import ACTION
    from lerobot_policy_hiw500_dit.data import install_language_conditioning
    from lerobot_policy_hiw500_dit.data.lang_sidecar import LangSidecar, frame_contents, compose_text
    from torch.utils.data import default_collate

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ks = [int(x) for x in args.ks.split(",")]
    kmax = max(ks)

    with open(SPLIT) as f:
        val_eps = sorted(int(e) for e in json.load(f)["val"])[: args.val_episodes]
    print(f"val episodes: {val_eps}")

    # --- DiT policies (use the persistent checkpoint's config to build the dataset) ---
    cfg_p = PreTrainedConfig.from_pretrained(os.path.abspath(args.dit_persistent))
    cfg_p.pretrained_path = os.path.abspath(args.dit_persistent)
    meta = LeRobotDatasetMetadata("HIW-500-MA2", root=MA2_ROOT)
    dts = resolve_delta_timestamps(cfg_p, meta)
    ds = LeRobotDataset(
        "HIW-500-MA2",
        root=MA2_ROOT,
        episodes=val_eps,
        delta_timestamps=dts,
        video_backend="pyav",
        tolerance_s=0.02,
    )
    install_language_conditioning(ds, sidecar_dir=SIDECAR_DIR, mode="persistent", subtask_dropout=0.0)

    n_obs = cfg_p.n_obs_steps
    start = n_obs - 1
    act_stats = ds.meta.stats["action"]
    lo = np.asarray(act_stats["min"], np.float32)
    hi = np.asarray(act_stats["max"], np.float32)
    sidecar = LangSidecar.load(SIDECAR_DIR)

    policy_p = make_policy(cfg=cfg_p, ds_meta=ds.meta).eval()
    pre_p, _ = make_pre_post_processors(
        policy_cfg=cfg_p,
        pretrained_path=cfg_p.pretrained_path,
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    policy_g = pre_g = None
    if args.dit_global:
        cfg_g = PreTrainedConfig.from_pretrained(os.path.abspath(args.dit_global))
        cfg_g.pretrained_path = os.path.abspath(args.dit_global)
        policy_g = make_policy(cfg=cfg_g, ds_meta=ds.meta).eval()
        pre_g, _ = make_pre_post_processors(
            policy_cfg=cfg_g,
            pretrained_path=cfg_g.pretrained_path,
            preprocessor_overrides={"device_processor": {"device": device}},
        )

    def dit_pred(policy, pre, item, text):
        it = dict(item)
        it["task"] = text
        for cam in (CAM_HEAD, CAM_LW, CAM_RW):
            if it[cam].dtype == torch.uint8:
                it[cam] = it[cam].to(torch.float32) / 255.0
        batch = default_collate([it])
        pb = pre(batch)
        with torch.no_grad():
            pred = policy._generate_actions(policy._prepare_batch(dict(pb)))  # (1,n_act,21) norm
        return _minmax_unnorm(pred[0, :kmax].float().cpu().numpy(), lo, hi)  # (kmax,21) phys

    def molmobot_pred(head, lw, rw, instruction, state):
        payload = {
            "head_cam": head,
            "left_wrist_cam": lw,
            "right_wrist_cam": rw,
            "instruction": instruction,
            "state": state.astype(np.float32),
            "num_steps": args.num_steps,
        }
        r = requests.post(args.molmobot_url, data=json_numpy.dumps(payload), timeout=60)
        r.raise_for_status()
        out = json_numpy.loads(r.content.decode("utf-8"))
        if "actions" not in out:
            raise RuntimeError(f"server error: {out}")
        return np.asarray(out["actions"], np.float32)  # (15,21) phys

    # accumulators: model -> K -> block -> [sum_l1, sum_mse, n]
    agg = {
        m: {k: collections.defaultdict(lambda: [0.0, 0.0, 0]) for k in ks}
        for m in ("molmobot", "dit_persist", "dit_global")
    }
    by_task = {
        m: collections.defaultdict(lambda: [0.0, 0]) for m in ("molmobot", "dit_persist", "dit_global")
    }
    n_done = 0

    ei = np.asarray(ds.hf_dataset["episode_index"])
    for pos in range(len(val_eps)):
        where = np.where(ei == val_eps[pos])[0]
        if where.size == 0:
            continue
        a, b = int(where[0]), int(where[-1]) + 1
        idxs = np.linspace(a + start + 1, b - kmax - 1, args.frames_per_ep).astype(int)
        idxs = sorted(set(int(i) for i in idxs if a + start <= i < b - kmax))
        for gi in idxs:
            try:
                item = ds[gi]
            except Exception as exc:
                print(f"  skip idx {gi}: {exc}")
                continue
            ep = int(np.asarray(item["episode_index"]).flatten()[-1])
            ts = float(np.asarray(item["timestamp"]).flatten()[-1])
            g = sidecar.global_task.get(ep, "?")
            subtask = frame_contents([ts], sidecar.timeline.get(ep, []), g)[0]
            gt = np.asarray(item[ACTION], np.float32)[start : start + kmax]  # (kmax,21) phys

            head = _to_hwc_uint8(item[CAM_HEAD])
            lw = _to_hwc_uint8(item[CAM_LW])
            rw = _to_hwc_uint8(item[CAM_RW])
            state = np.asarray(_last(item["observation.state"]), np.float32).reshape(-1)

            preds = {}
            try:
                preds["molmobot"] = molmobot_pred(head, lw, rw, subtask, state)
            except Exception as exc:
                print(f"  molmobot fail idx {gi}: {exc}")
            preds["dit_persist"] = dit_pred(
                policy_p, pre_p, item, compose_text(g, subtask, with_subtask=True)
            )
            if policy_g is not None:
                preds["dit_global"] = dit_pred(
                    policy_g, pre_g, item, compose_text(g, None, with_subtask=False)
                )

            for m, pr in preds.items():
                for k in ks:
                    kk = min(k, pr.shape[0], gt.shape[0])
                    err = np.abs(pr[:kk] - gt[:kk])
                    sq = (pr[:kk] - gt[:kk]) ** 2
                    for name, (x, y) in BLOCKS.items():
                        agg[m][k][name][0] += float(err[:, x:y].mean())
                        agg[m][k][name][1] += float(sq[:, x:y].mean())
                        agg[m][k][name][2] += 1
                    agg[m][k]["all"][0] += float(err.mean())
                    agg[m][k]["all"][1] += float(sq.mean())
                    agg[m][k]["all"][2] += 1
                by_task[m][g][0] += float(np.abs(pr[:1] - gt[:1]).mean())
                by_task[m][g][1] += 1
            n_done += 1
        print(f"ep {val_eps[pos]}: cumulative {n_done} frames scored")

    def blk(m, k, name, which):
        s = agg[m][k][name]
        return (s[which] / s[2]) if s[2] else float("nan")

    report = {
        "n_frames": n_done,
        "val_episodes": val_eps,
        "ks": ks,
        "l1_by_model_block": {},
        "mse_all_by_model": {},
        "l1_first_action_by_task": {},
    }
    print("\n" + "=" * 78)
    for k in ks:
        print(f"\n### horizon K={k}  (mean L1 in physical units, lower=better)")
        hdr = f"{'model':<13}" + "".join(f"{n:>11}" for n in list(BLOCKS) + ["ALL"])
        print(hdr)
        print("-" * len(hdr))
        for m in ("molmobot", "dit_persist", "dit_global"):
            if agg[m][k]["all"][2] == 0:
                continue
            row = f"{m:<13}" + "".join(f"{blk(m, k, n, 0):>11.4f}" for n in list(BLOCKS) + ["all"])
            print(row)
            report["l1_by_model_block"].setdefault(str(k), {})[m] = {
                n: blk(m, k, n, 0) for n in list(BLOCKS) + ["all"]
            }
            report["mse_all_by_model"].setdefault(str(k), {})[m] = blk(m, k, "all", 1)
    print("\n### first-action L1 by global task")
    for m in ("molmobot", "dit_persist", "dit_global"):
        report["l1_first_action_by_task"][m] = {
            g: (v[0] / v[1] if v[1] else None) for g, v in sorted(by_task[m].items())
        }

    out = args.out or os.path.join(
        os.path.dirname(os.path.abspath(args.dit_persistent).rstrip("/")), "compare_vs_molmobot.json"
    )
    with open(out, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
