"""Minimal ``mlp_policy`` reference baseline plugin (loaded by ``keeper.registry.build_policy``)."""

from collections.abc import Mapping
from typing import Any

from .config import MLPPolicyConfig


def build(cfg: MLPPolicyConfig | Mapping[str, Any]):
    """Build an ``MLPPolicy`` from an ``MLPPolicyConfig`` or mapping."""
    from .model import MLPPolicy                                  # lazy: keeps config imports torch-free

    return MLPPolicy.from_config(cfg)


__all__ = ["MLPPolicy", "MLPPolicyConfig", "build"]


def __getattr__(name: str) -> Any:
    """Lazily re-export ``MLPPolicy`` so ``config`` stays torch-free."""
    if name == "MLPPolicy":
        from . import model

        return model.MLPPolicy
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
