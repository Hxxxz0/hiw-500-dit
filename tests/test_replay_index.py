import numpy as np

from lerobot_policy_hiw500_dit.open_loop.replay import _returned_dataset_position


class _Subset:
    def __init__(self) -> None:
        self.hf_dataset = [{"index": 100}, {"index": 101}, {"index": 102}]

    def __len__(self) -> int:
        return len(self.hf_dataset)


def test_global_frame_id_resolves_to_local_subset_position() -> None:
    assert _returned_dataset_position(_Subset(), 1, {"index": np.array(102)}) == 2
