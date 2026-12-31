"""Frozen multimodal foundation-model encoders for KEEPER.

Contents:
- ``config.py``: ``torch``-free ``SmolVLMConfig`` dataclass and ``SMOLVLM_MODEL_ID``.
- ``smolvlm.py``: frozen ``SmolVLM`` wrapper around HuggingFace
  ``SmolVLM-256M-Instruct`` (SigLIP vision + 4x4 pixel-shuffle connector +
  SmolLM2-135M text backbone) and pure-PyTorch ``preprocess_smolvlm_images``.
"""

from typing import Any

__all__ = [
    "SMOLVLM_MODEL_ID",
    "SmolVLM",
    "SmolVLMConfig",
    "preprocess_smolvlm_images",
]


def __getattr__(name: str) -> Any:
    """Lazily re-export public symbols so ``keeper.encoders.config`` stays torch-free and ``python -m keeper.encoders.smolvlm`` runs cleanly."""
    if name in ("SMOLVLM_MODEL_ID", "SmolVLMConfig"):
        from . import config

        return getattr(config, name)
    if name in ("SmolVLM", "preprocess_smolvlm_images"):
        from . import smolvlm

        return getattr(smolvlm, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
