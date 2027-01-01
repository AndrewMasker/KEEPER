"""Stage-2/3a Value training runner plugin (loaded by ``keeper.registry.build_model``)."""

from collections.abc import Mapping
from typing import Any

from .config import VALUE_TARGET_MODES, ValueTrainConfig


def build(cfg: ValueTrainConfig | Mapping[str, Any], **kwargs: Any):
    """Build a ``ValueTrainModel`` from a ``ValueTrainConfig`` or mapping."""
    from .model import ValueTrainModel                            # lazy: keeps config imports torch-free

    return ValueTrainModel.from_config(cfg, **kwargs)


__all__ = ["VALUE_TARGET_MODES", "ValueTrainConfig", "ValueTrainModel", "build"]


def __getattr__(name: str) -> Any:
    """Lazily re-export ``ValueTrainModel`` so ``config`` stays torch-free."""
    if name == "ValueTrainModel":
        from . import model

        return model.ValueTrainModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
