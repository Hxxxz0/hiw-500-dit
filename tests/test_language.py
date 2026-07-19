import math

import numpy as np

from lerobot_policy_hiw500_dit.data.lang_sidecar import LangSidecar, compose_text, frame_contents


def test_compose_text_templates() -> None:
    assert compose_text("clean room.", None, with_subtask=False) == "Task: clean room."
    assert (
        compose_text("clean room.", "pick up book.", with_subtask=True)
        == "Task: clean room. Current step: pick up book."
    )


def test_timeline_lookup_and_boundary() -> None:
    timeline = [(0.0, "start"), (2.0, "finish")]
    assert frame_contents(np.array([0.0, 1.9, 2.0]), timeline, "fallback") == ["start", "start", "finish"]
    sidecar = LangSidecar({3: "task"}, {3: timeline}, ["finish"], {"finish": 0})
    nxt, frames, valid = sidecar.next_subtask_and_boundary(3, 1.5)
    assert (nxt, frames, valid) == ("finish", 15.0, True)
    nxt, frames, valid = sidecar.next_subtask_and_boundary(3, 2.0)
    assert nxt is None and math.isnan(frames) and not valid
