from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.video_utils import FrameTimestampError

from lerobot_policy_hiw500_dit.data.language_conditioned_dataset import LanguageConditionedDataset


def test_retry_stays_in_same_episode(monkeypatch) -> None:
    dataset = object.__new__(LanguageConditionedDataset)
    dataset._test_hf_dataset = [
        {"episode_index": 0},
        {"episode_index": 0},
        {"episode_index": 1},
        {"episode_index": 1},
        {"episode_index": 1},
        {"episode_index": 2},
    ]
    monkeypatch.setattr(
        LanguageConditionedDataset,
        "num_frames",
        property(lambda self: len(self._test_hf_dataset)),
    )
    monkeypatch.setattr(
        LanguageConditionedDataset,
        "hf_dataset",
        property(lambda self: self._test_hf_dataset),
    )
    visited = []

    def fake_getitem(self, index):
        visited.append(index)
        if index == 2:
            raise FrameTimestampError("bad timestamp")
        return {"episode_index": self.hf_dataset[index]["episode_index"], "index": index}

    monkeypatch.setattr(LeRobotDataset, "__getitem__", fake_getitem)
    item = dataset._robust_getitem(2)
    assert item["index"] == 3
    assert visited == [2, 3]
    assert item["episode_index"] == 1
