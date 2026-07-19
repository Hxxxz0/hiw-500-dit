import json
from types import SimpleNamespace

import numpy as np

from lerobot_policy_hiw500_dit.open_loop import bundle as bundle_module
from lerobot_policy_hiw500_dit.open_loop.metrics import DIM_NAMES
from lerobot_policy_hiw500_dit.open_loop.replay import CAMERA_ORDER


class _Writer:
    def __init__(self, path, width, height, fps):
        self.path = path
        self.frames = []

    def write(self, frame):
        self.frames.append(frame)

    def close(self):
        pass


def test_write_versioned_bundle(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(bundle_module, "_H264Writer", _Writer)
    cameras = {key: np.zeros((16, 16, 3), np.uint8) for key in CAMERA_ORDER}
    frames = [
        SimpleNamespace(
            cameras=cameras,
            arm_joints=np.zeros(14, np.float32),
            frame_index=i,
            timestamp=i / 30,
            prompt="Task: test.",
            global_task="test",
            active_subtask="test",
        )
        for i in range(2)
    ]
    bundle_module.write_sim_bundle(
        str(tmp_path),
        frames,
        np.zeros((2, 21), np.float32),
        np.ones((2, 21), np.float32),
        fps=30,
        episode=4,
        dim_names=DIM_NAMES,
        checkpoint_slug="preview-250000",
        replan_interval=24,
        replan_frames=np.array([0], np.int32),
    )
    with np.load(tmp_path / "actions.npz", allow_pickle=False) as archive:
        assert int(archive["schema_version"]) == 1
        assert archive["pred"].shape == (2, 21)
        assert tuple(str(x) for x in archive["dim_names"]) == DIM_NAMES
    manifest = json.loads((tmp_path / "bundle_manifest.json").read_text())
    assert manifest["schema_version"] == 1
    assert manifest["action_contract"]["gripper"] == "0=closed, 1=open"
