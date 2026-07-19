import json

from lerobot_policy_hiw500_dit.train import _load_split_episodes


def test_load_split_is_sorted(tmp_path) -> None:
    path = tmp_path / "split.json"
    path.write_text(json.dumps({"train": [4, 1], "val": [3, 2]}))
    assert _load_split_episodes(str(path), "train") == [1, 4]
    assert _load_split_episodes(str(path), "val") == [2, 3]
