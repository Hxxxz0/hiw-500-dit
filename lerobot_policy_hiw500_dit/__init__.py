"""hiw500-dit: Oracle Persistent-Conditioned Multi-Task DiT on HIW-500 (offline).

Importing this package (which lerobot's ``register_third_party_plugins()`` does
automatically at ``lerobot-train`` startup, because the distribution name starts
with ``lerobot_policy_``) triggers registration of the Phase-3 subclass policy
``multi_task_dit_hiw``.

Phase 0/1/2 use the *stock* ``multi_task_dit`` policy and only need the dataset
wrapper (``.data``); the Phase-3 subclass import is guarded so this package always
imports cleanly even before the Phase-3 files exist / while lerobot is absent.
"""

from __future__ import annotations

import logging

__version__ = "0.1.0"

# Always-safe: the language-conditioning dataset wrapper (pure pandas + torch).
from . import data  # noqa: F401,E402

# Phase-3 policy registration (needs lerobot installed). Guarded so a missing /
# not-yet-written policy module never breaks `import lerobot_policy_hiw500_dit`.
try:
    from . import policy  # noqa: F401
except Exception as exc:  # pragma: no cover - Phase 3 optional
    logging.getLogger(__name__).info(
        "lerobot_policy_hiw500_dit: Phase-3 policy not registered (%s); "
        "stock multi_task_dit still usable for Phase 0/1/2.",
        exc,
    )
