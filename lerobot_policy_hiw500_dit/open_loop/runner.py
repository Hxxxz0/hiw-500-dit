"""Open-loop DiT runner — public API only, saved processors only.

Loads a checkpoint (config + weights + serialized pre/postprocessors) and predicts one
physical action per recorded frame via the canonical public path:

    raw observation -> saved preprocessor -> policy.select_action -> saved postprocessor

``select_action`` owns the 2-frame observation queue and the ``n_action_steps`` action
FIFO, so calling it once per frame reproduces deployment timing: re-plan every
``n_action_steps`` frames, execute the chunk tail in between. No private policy methods
(``_generate_actions`` / ``_prepare_batch`` / ``_queues``) are touched, and normalization
uses the checkpoint's own processors (no hand-rolled min-max).
"""

from __future__ import annotations

import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_policy, make_pre_post_processors


class OpenLoopRunner:
    """Deployment-faithful open-loop predictor for one checkpoint."""

    def __init__(self, cfg: PreTrainedConfig, policy, preprocessor, postprocessor, device: str) -> None:
        self.cfg = cfg
        self.policy = policy
        self.preprocessor = preprocessor
        self.postprocessor = postprocessor
        self.device = device

    @classmethod
    def load(cls, checkpoint_path: str, *, device: str, ds_meta) -> "OpenLoopRunner":
        """Load policy + serialized processors from ``checkpoint_path`` (a ``pretrained_model`` dir).

        ``ds_meta`` (the replay dataset's ``.meta``, already 21-D-remapped) sizes ``make_policy``
        consistently with the checkpoint; processors come from the saved JSON/safetensors.
        """
        cfg = PreTrainedConfig.from_pretrained(checkpoint_path)
        cfg.pretrained_path = checkpoint_path
        cfg.device = device
        policy = make_policy(cfg=cfg, ds_meta=ds_meta).eval()
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=cfg,
            pretrained_path=checkpoint_path,
            preprocessor_overrides={"device_processor": {"device": device}},
        )
        return cls(cfg, policy, preprocessor, postprocessor, device)

    @property
    def n_action_steps(self) -> int:
        return int(self.cfg.n_action_steps)

    @property
    def input_keys(self) -> list[str]:
        return list(self.cfg.input_features.keys())

    def reset(self) -> None:
        """Clear policy queues (and processor state, if any) at an episode boundary."""
        self.policy.reset()
        for proc in (self.preprocessor, self.postprocessor):
            reset = getattr(proc, "reset", None)
            if callable(reset):
                reset()

    def is_replan_frame(self, step_idx: int) -> bool:
        """True when ``select_action`` regenerates a fresh chunk (step 0, n, 2n, ...)."""
        return step_idx % self.n_action_steps == 0

    @torch.inference_mode()
    def predict(self, observation: dict) -> np.ndarray:
        """One recorded observation (unbatched dict + ``task``) -> (action_dim,) physical action."""
        processed = self.preprocessor(observation)
        action = self.policy.select_action(processed)
        out = self.postprocessor(action)
        arr = (
            out.detach().float().cpu().numpy() if torch.is_tensor(out) else np.asarray(out, dtype=np.float32)
        )
        return arr.reshape(-1).astype(np.float32)
