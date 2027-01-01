"""Frozen multimodal foundation-model encoders for KEEPER.

Encoder plugins live under ``keeper/encoders/<name>/`` and implement the
``VLMEncoder`` protocol (loaded dynamically by ``keeper.registry.build_encoder``):

- ``base.py``: ``torch``-free ``VLMEncoder`` protocol
- ``config.py``: ``torch``-free ``BaseEncoderConfig`` dataclass
- ``smolvlm/``: default frozen ``SmolVLM-256M-Instruct`` plugin
"""

from typing import Any

__all__ = [
    "BaseEncoderConfig",
    "SMOLVLM_MODEL_ID",
    "SmolVLM",
    "SmolVLMConfig",
    "VLMEncoder",
    "preprocess_smolvlm_images",
]


def __getattr__(name: str) -> Any:
    """Lazily re-export public symbols so ``base`` and ``config`` imports stay torch-free."""
    if name == "VLMEncoder":
        from . import base

        return base.VLMEncoder
    if name == "BaseEncoderConfig":
        from . import config

        return config.BaseEncoderConfig
    if name in ("SMOLVLM_MODEL_ID", "SmolVLMConfig"):
        from .smolvlm import config as smolvlm_config

        return getattr(smolvlm_config, name)
    if name in ("SmolVLM", "preprocess_smolvlm_images"):
        from .smolvlm import model as smolvlm_model

        return getattr(smolvlm_model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
