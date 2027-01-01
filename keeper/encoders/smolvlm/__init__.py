"""SmolVLM frozen encoder plugin (loaded by ``keeper.registry.build_encoder``).

- ``config.py``: ``torch``-free ``SmolVLMConfig`` and ``SMOLVLM_MODEL_ID``
- ``model.py``: frozen ``SmolVLM`` wrapper implementing ``VLMEncoder``,
  pure-PyTorch ``preprocess_smolvlm_images``, and CLI smoke test
- ``__main__.py``: entry point for ``python -m keeper.encoders.smolvlm``
"""

from collections.abc import Mapping
from typing import Any

from .config import SMOLVLM_MODEL_ID, SmolVLMConfig


def build(cfg: SmolVLMConfig | Mapping[str, Any]):
    """Build a frozen ``SmolVLM`` from a ``SmolVLMConfig`` or plain config mapping."""
    from .model import SmolVLM                                    # lazy: keeps config imports torch/transformers-free

    return SmolVLM.from_config(cfg)


__all__ = [
    "SMOLVLM_MODEL_ID",
    "SmolVLM",
    "SmolVLMConfig",
    "build",
    "preprocess_smolvlm_images",
]


def __getattr__(name: str) -> Any:
    """Lazily re-export torch/HF symbols so ``keeper.encoders.smolvlm.config`` stays torch-free."""
    if name in ("SmolVLM", "preprocess_smolvlm_images"):
        from . import model

        return getattr(model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
