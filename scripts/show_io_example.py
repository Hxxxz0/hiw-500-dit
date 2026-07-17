#!/usr/bin/env python3
"""Dump ONE concrete (input -> output) example of the persistent DiT.

Saves the 3 camera images as PNGs and prints: the exact text prompt, the 21-D
robot state (labeled), and the predicted 24-step x 21-D action chunk (physical)
next to the ground-truth action. No training disturbed (runs on its own GPU).
"""
from __future__ import annotations
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

MA2_ROOT = os.environ["MA2_ROOT"]
SIDECAR = os.environ["HIW_SIDECAR_DIR"]
SPLIT = os.environ["HIW_SPLIT"]
CKPT = os.environ.get("CKPT", "outputs/persistent/checkpoints/last/pretrained_model")
OUTDIR = os.environ.get("OUTDIR", "outputs/io_example")
os.makedirs(OUTDIR, exist_ok=True)

DIM = (["base_vx", "base_vy", "base_vyaw", "torso_roll", "torso_pitch", "torso_yaw", "height"]
       + [f"L_ee_{a}" for a in ("x", "y", "z", "rx", "ry", "rz")]
       + [f"R_ee_{a}" for a in ("x", "y", "z", "rx", "ry", "rz")]
       + ["L_grip", "R_grip"])

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.utils.constants import ACTION
from lerobot_policy_hiw500_dit.data import install_language_conditioning
from torch.utils.data import default_collate
from PIL import Image

dev = "cuda" if torch.cuda.is_available() else "cpu"
cfg = PreTrainedConfig.from_pretrained(CKPT); cfg.pretrained_path = CKPT
meta = LeRobotDatasetMetadata("HIW-500-MA2", root=MA2_ROOT)
dts = resolve_delta_timestamps(cfg, meta)
ep = sorted(int(e) for e in json.load(open(SPLIT))["val"])[0]
ds = LeRobotDataset("HIW-500-MA2", root=MA2_ROOT, episodes=[ep], delta_timestamps=dts,
                    video_backend="pyav", tolerance_s=0.02)
install_language_conditioning(ds, sidecar_dir=SIDECAR, mode="persistent", subtask_dropout=0.0)

n_obs, n_act = cfg.n_obs_steps, cfg.n_action_steps
idx = min(len(ds) // 3, len(ds) - n_act - 1)   # a mid-episode frame
item = ds[idx]
CAMS = ["observation.images.head", "observation.images.left_wrist", "observation.images.right_wrist"]

print("=" * 70)
print("INPUTS")
print("=" * 70)
print(f"episode={ep}  frame_idx={idx}  n_obs_steps={n_obs} (model sees {n_obs} past frames)")
print("\n[1] TEXT PROMPT (CLIP condition):")
print("    ", repr(item["task"]))
print("\n[2] 3 CAMERA IMAGES (RGB), current frame:")
for c in CAMS:
    t = item[c]
    cur = t[-1] if t.ndim == 4 else t
    arr = (cur.permute(1, 2, 0).numpy() if cur.dtype != torch.uint8
           else cur.permute(1, 2, 0).numpy())
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
    png = os.path.join(OUTDIR, c.split(".")[-1] + ".png")
    Image.fromarray(arr).save(png)
    print(f"    {c:38s} shape(t,C,H,W)={tuple(t.shape)}  mean_px={arr.mean():.0f}  -> {png}")
print("\n[3] ROBOT STATE (21-D, current frame):")
st = np.asarray(item["observation.state"][-1], np.float32)
for i in range(0, 21, 7):
    print("    " + "  ".join(f"{DIM[j]}={st[j]:+.3f}" for j in range(i, min(i + 7, 21))))

# ---- run the model ----
it = dict(item)
for c in CAMS:
    if it[c].dtype == torch.uint8:
        it[c] = it[c].to(torch.float32) / 255.0
pre, _ = make_pre_post_processors(policy_cfg=cfg, pretrained_path=CKPT,
                                  preprocessor_overrides={"device_processor": {"device": dev}})
policy = make_policy(cfg=cfg, ds_meta=ds.meta).eval()
pb = pre(default_collate([it]))
with torch.no_grad():
    pred = policy._generate_actions(policy._prepare_batch(dict(pb)))[0].float().cpu().numpy()  # (24,21) norm
lo = np.asarray(ds.meta.stats["action"]["min"], np.float32)
hi = np.asarray(ds.meta.stats["action"]["max"], np.float32)
span = np.where((hi - lo) > 1e-8, hi - lo, 1.0)
pred_phys = (pred + 1) * 0.5 * span + lo
start = n_obs - 1
gt_phys = np.asarray(item[ACTION], np.float32)[start:start + n_act]

print("\n" + "=" * 70)
print(f"OUTPUT: predicted action chunk = ({n_act}, 21)  (next {n_act} steps @30Hz = {n_act/30:.1f}s)")
print("=" * 70)
print("Each of the 21 dims is one WBC command. Showing steps t+1, t+6, t+12, t+24:")
hdr = "dim              " + "".join(f"{f'pred t+{k+1}':>11}" for k in (0, 5, 11, 23)) + f"{'|  GT t+1':>12}"
print(hdr); print("-" * len(hdr))
for d in range(21):
    row = f"{DIM[d]:16s}" + "".join(f"{pred_phys[k, d]:>11.3f}" for k in (0, 5, 11, 23)) + f"{gt_phys[0, d]:>12.3f}"
    print(row)
mae = np.abs(pred_phys - gt_phys).mean()
print(f"\nchunk MAE vs GT (physical) = {mae:.4f}")
np.savez(os.path.join(OUTDIR, "io_example.npz"), pred=pred_phys, gt=gt_phys,
         state=st, task=item["task"], dim_names=np.array(DIM))
print(f"saved arrays + 3 camera PNGs to {OUTDIR}/")
