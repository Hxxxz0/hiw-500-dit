"""Phase-3 (optional) subclass policy: ``multi_task_dit_hiw``.

Populated only when the auxiliary-supervision experiment is implemented. Importing
this package registers the subclass via ``@PreTrainedConfig.register_subclass``.
Until then it is intentionally empty so ``import lerobot_policy_hiw500_dit`` and the
stock Phase-0/1/2 runs work without a registered subclass.
"""

from __future__ import annotations

# Phase 3 will add:
#   from .configuration_multi_task_dit_hiw import MultiTaskDiTHiwConfig  # noqa: F401
#   from .modeling_multi_task_dit_hiw import MultiTaskDiTHiwPolicy       # noqa: F401
