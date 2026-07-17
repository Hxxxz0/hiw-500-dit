"""Data layer: language sidecar + language-conditioned dataset wrapper."""

from __future__ import annotations

from .lang_sidecar import (  # noqa: F401
    LangSidecar,
    compose_text,
    frame_contents,
    parse_timeline,
)
from .language_conditioned_dataset import (  # noqa: F401
    LanguageConditionedDataset,
    install_language_conditioning,
)
