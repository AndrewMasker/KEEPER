"""Stage-2/3b Policy training runner plugin (loaded by ``keeper.registry.build_model``)."""

from collections.abc import Mapping
from typing import Any

from .config import PolicyTrainConfig


def build(cfg: PolicyTrainConfig | Mapping[str, Any], **kwargs: Any):
    """Build a ``PolicyTrainModel`` from a ``PolicyTrainConfig`` or mapping."""
    from .model import PolicyTrainModel                           # lazy: keeps config imports torch-free

    return PolicyTrainModel.from_config(cfg, **kwargs)


__all__ = ["PolicyTrainConfig", "PolicyTrainModel", "build"]


def __getattr__(name: str) -> Any:
    """Lazily re-export ``PolicyTrainModel`` so ``config`` stays torch-free."""
    if name == "PolicyTrainModel":
        from . import model

        return model.PolicyTrainModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
