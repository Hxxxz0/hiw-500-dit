"""Custom `lerobot-train` entry: inject the 95/5 split + language-conditioning wrapper.

`lerobot-train` has no `--dataset.class` knob, so we reuse lerobot's entire training
loop verbatim and only monkeypatch the module-level `make_dataset` it calls to:

  1. set `cfg.dataset.episodes` to the fixed train/val split (via HIW_SPLIT[_ROLE]),
  2. re-bless the constructed LeRobotDataset into LanguageConditionedDataset.

All experiment knobs come from env vars (set by the train_*.sh scripts) so we never
fight draccus' CLI parsing of TrainPipelineConfig:

  HIW_SIDECAR_DIR   (required)  dir with episode_lang.parquet + subtask_vocab_hiw.json
  HIW_LANG_MODE     global|persistent          (default persistent)
  HIW_SUBTASK_DROPOUT  float                    (default 0.1; persistent only)
  HIW_SPLIT         path to train_val_split.json (optional; else all episodes)
  HIW_SPLIT_ROLE    train|val                   (default train)
  HIW_AUX           0|1                          (default 0; Phase 3)
  HIW_BOUNDARY_DELTA int frames                  (default 24; Phase 3)

Launch:
  accelerate launch --multi_gpu --num_processes=6 --mixed_precision=bf16 \
    lerobot_policy_hiw500_dit/train.py --policy.type=multi_task_dit --dataset.repo_id=... ...
"""

from __future__ import annotations

import json
import logging
import os

import lerobot.scripts.lerobot_train as LT
from lerobot.utils.import_utils import register_third_party_plugins

from lerobot_policy_hiw500_dit.data import install_language_conditioning

_ORIG_MAKE_DATASET = LT.make_dataset


def _load_split_episodes(split_path: str, role: str) -> list[int]:
    with open(split_path) as f:
        split = json.load(f)
    key = "val" if role == "val" else "train"
    if key not in split:
        raise KeyError(f"split file {split_path} has no '{key}' key (keys={list(split)})")
    return sorted(int(e) for e in split[key])


def _patched_make_dataset(cfg):
    sidecar_dir = os.environ.get("HIW_SIDECAR_DIR")
    if not sidecar_dir:
        raise RuntimeError("HIW_SIDECAR_DIR is not set (needed for language conditioning).")
    mode = os.environ.get("HIW_LANG_MODE", "persistent")
    dropout = float(os.environ.get("HIW_SUBTASK_DROPOUT", "0.1"))
    aux = os.environ.get("HIW_AUX", "0") == "1"
    bdelta = int(os.environ.get("HIW_BOUNDARY_DELTA", "24"))
    split_path = os.environ.get("HIW_SPLIT")
    role = os.environ.get("HIW_SPLIT_ROLE", "train")

    # Which episodes to TRAIN on: CLI --dataset.episodes wins, else the split file.
    restrict_eps = None
    if cfg.dataset.episodes is not None:
        restrict_eps = [int(e) for e in cfg.dataset.episodes]
    elif split_path:
        restrict_eps = _load_split_episodes(split_path, role)

    # IMPORTANT: build the FULL dataset. EpisodeAwareSampler indexes with ABSOLUTE
    # frame indices taken from the full meta.episodes; those are only valid on the
    # un-subsetted dataset (a subset re-indexes frames to [0,len), so absolute
    # indices overflow -> IndexError). We enforce the train/val split by restricting
    # the SAMPLER via dataset.episodes (its only consumer in lerobot_train).
    cfg.dataset.episodes = None
    dataset = _ORIG_MAKE_DATASET(cfg)
    if restrict_eps is not None:
        dataset.episodes = set(restrict_eps)  # O(1) membership for the sampler's filter
        logging.info(
            "hiw500-dit: sampler restricted to %d episodes (role=%s, full dataset)",
            len(restrict_eps), role,
        )
    install_language_conditioning(
        dataset,
        sidecar_dir=sidecar_dir,
        mode=mode,
        subtask_dropout=dropout,
        aux=aux,
        boundary_delta_frames=bdelta,
    )
    logging.info(
        "hiw500-dit: language conditioning mode=%s subtask_dropout=%.2f aux=%s", mode, dropout, aux
    )
    return dataset


def main() -> None:
    register_third_party_plugins()
    # Patch the name as bound inside the train module (it did `from lerobot.datasets import make_dataset`).
    LT.make_dataset = _patched_make_dataset
    LT.train()  # @parser.wrap() -> parses argv (draccus TrainPipelineConfig)


if __name__ == "__main__":
    main()
