"""Perceiver HL-Gauss Value Tower plugin (loaded by ``keeper.registry.build_value``)."""

from collections.abc import Mapping
from typing import Any

from .config import VLMValueConfig


def build(cfg: VLMValueConfig | Mapping[str, Any]):
    """Build a ``VLMValueHead`` from a ``VLMValueConfig`` or mapping."""
    from .model import VLMValueHead                               # lazy: keeps config imports torch-free

    return VLMValueHead.from_config(cfg)


__all__ = ["VLMValueConfig", "VLMValueHead", "build", "hl_gauss_expected", "hl_gauss_targets"]


def __getattr__(name: str) -> Any:
    """Lazily re-export PyTorch symbols so ``config`` stays torch-free."""
    if name in ("VLMValueHead", "hl_gauss_expected", "hl_gauss_targets"):
        from . import model

        return getattr(model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
