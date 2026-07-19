"""Synchronized open-loop comparison video.

Composes, per recorded frame: the three recorded cameras (``head | left_wrist |
right_wrist``), a status/prompt panel, and four action-trace lanes (one per body block)
where the recorded GT (blue) and the model prediction (orange) grow over time with a
cursor and 0.8 s re-plan gridlines. Encoded to H.264 / yuv420p via PyAV for portability.

The video is a faithful open-loop artifact: the picture is always the *recorded*
observation; only the overlaid prediction curve comes from the model.
"""

from __future__ import annotations

from pathlib import Path

import av
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .metrics import BLOCKS, DIM_NAMES  # noqa: E402
from .replay import CAMERA_ORDER  # noqa: E402

_GT_COLOR = "#1f77b4"
_PRED_COLOR = "#ff7f0e"
_CAM_TITLES = {
    "observation.images.head": "head",
    "observation.images.left_wrist": "left wrist",
    "observation.images.right_wrist": "right wrist",
}
_DPI = 100
_FIG_W, _FIG_H = 1920, 1080  # even dims required by yuv420p


class _H264Writer:
    """Minimal PyAV writer: fixed-size RGB uint8 frames -> H.264/yuv420p MP4."""

    def __init__(self, path: str | Path, width: int, height: int, fps: int) -> None:
        self.container = av.open(str(path), mode="w")
        self.stream = self.container.add_stream("libx264", rate=int(round(fps)))
        self.stream.width = int(width)
        self.stream.height = int(height)
        self.stream.pix_fmt = "yuv420p"
        self.stream.options = {"crf": "20", "preset": "medium"}

    def write(self, rgb: np.ndarray) -> None:
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")
        for packet in self.stream.encode(frame):
            self.container.mux(packet)

    def close(self) -> None:
        for packet in self.stream.encode():  # flush
            self.container.mux(packet)
        self.container.close()


def _lane_ylim(gt: np.ndarray, pred: np.ndarray, a: int, b: int) -> tuple[float, float]:
    lo = float(min(gt[:, a:b].min(), pred[:, a:b].min()))
    hi = float(max(gt[:, a:b].max(), pred[:, a:b].max()))
    if hi - lo < 1e-6:
        lo, hi = lo - 0.5, hi + 0.5
    m = 0.08 * (hi - lo)
    return lo - m, hi + m


def render_comparison(
    frames: list,
    pred_traj: np.ndarray,
    gt_traj: np.ndarray,
    *,
    out_path: str | Path,
    fps: int,
    n_action_steps: int,
    title: str | None = None,
) -> str:
    """Write the comparison MP4 and return its path.

    ``frames`` (list[RawFrame], length N) supplies cameras + per-frame language;
    ``pred_traj`` / ``gt_traj`` are aligned physical ``(N, 21)`` arrays.
    """
    pred_traj = np.asarray(pred_traj, dtype=np.float32)
    gt_traj = np.asarray(gt_traj, dtype=np.float32)
    n = len(frames)
    if not (pred_traj.shape[0] == gt_traj.shape[0] == n):
        raise ValueError(f"length mismatch: frames={n}, pred={pred_traj.shape}, gt={gt_traj.shape}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    x = np.arange(n)
    replan_x = [i for i in range(n) if i % max(1, n_action_steps) == 0]
    cum_l1 = np.cumsum(np.abs(pred_traj - gt_traj), axis=0) / np.arange(1, n + 1)[:, None]  # running mean

    fig = plt.figure(figsize=(_FIG_W / _DPI, _FIG_H / _DPI), dpi=_DPI)
    gs = fig.add_gridspec(
        2,
        4,
        height_ratios=[1.12, 1.0],
        hspace=0.30,
        wspace=0.20,
        left=0.025,
        right=0.99,
        top=0.90,
        bottom=0.07,
    )
    cam_axes = [fig.add_subplot(gs[0, j]) for j in range(3)]
    info_ax = fig.add_subplot(gs[0, 3])
    info_ax.axis("off")
    lane_axes = [fig.add_subplot(gs[1, j]) for j in range(4)]

    # --- static camera artists (updated per frame) ---
    cam_imgs = []
    for ax, cam in zip(cam_axes, CAMERA_ORDER):
        im = ax.imshow(frames[0].cameras[cam])
        ax.set_title(_CAM_TITLES.get(cam, cam), fontsize=13)
        ax.axis("off")
        cam_imgs.append(im)

    # --- lane artists: one growing GT + pred line per dim, cursor, replan gridlines ---
    gt_lines: list[list] = []
    pred_lines: list[list] = []
    cursors = []
    for ax, (name, (a, b)) in zip(lane_axes, BLOCKS.items()):
        for rx in replan_x:
            ax.axvline(rx, color="0.85", lw=0.6, zorder=0)
        g_lines, p_lines = [], []
        for d in range(a, b):
            (gl,) = ax.plot([], [], color=_GT_COLOR, lw=1.3, alpha=0.9)
            (pl,) = ax.plot([], [], color=_PRED_COLOR, lw=1.1, alpha=0.85)
            g_lines.append(gl)
            p_lines.append(pl)
        gt_lines.append(g_lines)
        pred_lines.append(p_lines)
        cursors.append(ax.axvline(0, color="0.35", lw=1.0, ls="--"))
        ax.set_xlim(0, max(1, n - 1))
        # grippers are binary [0,1]; a fixed range avoids zooming into ~1e-4 noise.
        ax.set_ylim(-0.05, 1.05) if name == "gripper" else ax.set_ylim(*_lane_ylim(gt_traj, pred_traj, a, b))
        ax.set_xlabel("frame", fontsize=9)
        ax.grid(alpha=0.2)
        ax.tick_params(labelsize=8)
    lane_axes[0].plot([], [], color=_GT_COLOR, lw=2, label="GT")
    lane_axes[0].plot([], [], color=_PRED_COLOR, lw=2, label="pred")
    lane_axes[0].legend(loc="upper left", fontsize=8, ncol=2, framealpha=0.6)

    info_text = info_ax.text(
        0.0, 1.0, "", va="top", ha="left", fontsize=12, family="monospace", transform=info_ax.transAxes
    )
    suptitle = fig.suptitle("", fontsize=15)

    writer = _H264Writer(out_path, _FIG_W, _FIG_H, fps)
    try:
        for t in range(n):
            fr = frames[t]
            for im, cam in zip(cam_imgs, CAMERA_ORDER):
                im.set_data(fr.cameras[cam])
            for li, (name, (a, b)) in enumerate(BLOCKS.items()):
                for k, d in enumerate(range(a, b)):
                    gt_lines[li][k].set_data(x[: t + 1], gt_traj[: t + 1, d])
                    pred_lines[li][k].set_data(x[: t + 1], pred_traj[: t + 1, d])
                cursors[li].set_xdata([t, t])
                lane_axes[li].set_title(f"{name}   L1={cum_l1[t, a:b].mean():.3f}", fontsize=11)

            replan = t % max(1, n_action_steps) == 0
            suptitle.set_text(
                f"{title or 'open-loop replay'}   |   ep {fr.episode_index}   "
                f"frame {fr.frame_index}   t={fr.timestamp:5.2f}s   |   "
                f"{'REPLAN ●' if replan else 'execute chunk'}"
            )
            worst = int(np.argmax(np.abs(pred_traj[t] - gt_traj[t])))
            info_text.set_text(
                "PROMPT (CLIP):\n"
                + _wrap(fr.prompt, 30)
                + f"\n\nglobal : {_wrap(fr.global_task, 28, 4)}"
                + f"\nsubtask: {_wrap(fr.active_subtask, 28, 4)}"
                + "\n\nrunning L1 (physical):\n"
                + "\n".join(f"  {k:<11}{cum_l1[t, a:b].mean():.3f}" for k, (a, b) in BLOCKS.items())
                + f"\n  {'ALL':<11}{cum_l1[t].mean():.3f}"
                + f"\n\nworst dim @t: {DIM_NAMES[worst]}"
                + f"\n  pred {pred_traj[t, worst]:+.3f}  gt {gt_traj[t, worst]:+.3f}"
            )

            fig.canvas.draw()
            buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
            w, h = fig.canvas.get_width_height()
            writer.write(buf.reshape(h, w, 4)[:, :, :3])
    finally:
        writer.close()
        plt.close(fig)
    return str(out_path)


def _wrap(text: str, width: int, max_lines: int = 6) -> str:
    import textwrap

    lines = textwrap.wrap(str(text), width=width) or [""]
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1][: width - 1] + "…"
    return "\n".join(lines)
