"""Task-agnostic Stage-1 WorldModel plugin (loaded by ``keeper.registry.build_model``).

- ``config.py``: ``torch``-free ``WorldModelConfig`` and submodule configs
- ``predictor.py``: action-conditioned prediction model P with input-side ``slot_emb``
- ``perception.py``: multi-view perception readout R with ``cam_emb`` and missing-camera support
- ``corrector.py``: correction model C with residual skip and manifold noise
- ``proprio.py``: proprioception readout head D_prop
- ``decoder.py``: multi-view VLM visual token decoder D_vis
- ``model.py``: ``WorldModel``, ``Belief``, and ``SampledBeliefs``
"""

from collections.abc import Mapping
from typing import Any

from .config import (
    CorrectorConfig,
    DecoderConfig,
    PerceptionConfig,
    PredictorConfig,
    ProprioReadoutConfig,
    WorldModelConfig,
    WorldModelLossConfig,
)


def build(cfg: WorldModelConfig | Mapping[str, Any], **kwargs: Any):
    """Build a ``WorldModel`` from a ``WorldModelConfig`` or plain config mapping."""
    from .model import WorldModel                                 # lazy: keeps config imports torch-free

    return WorldModel.from_config(cfg, **kwargs)


__all__ = [
    "Belief",
    "Corrector",
    "CorrectorConfig",
    "DecoderConfig",
    "MultiViewDecoder",
    "MultiViewPerceptionReadout",
    "PerceptionConfig",
    "Predictor",
    "PredictorConfig",
    "ProprioReadout",
    "ProprioReadoutConfig",
    "SampledBeliefs",
    "WorldModel",
    "WorldModelConfig",
    "WorldModelLossConfig",
    "build",
]


def __getattr__(name: str) -> Any:
    """Lazily re-export PyTorch modules so ``keeper.models.world_model.config`` stays torch-free."""
    if name in ("Belief", "SampledBeliefs", "WorldModel"):
        from . import model

        return getattr(model, name)
    if name == "Predictor":
        from . import predictor

        return predictor.Predictor
    if name == "MultiViewPerceptionReadout":
        from . import perception

        return perception.MultiViewPerceptionReadout
    if name == "Corrector":
        from . import corrector

        return corrector.Corrector
    if name == "ProprioReadout":
        from . import proprio

        return proprio.ProprioReadout
    if name == "MultiViewDecoder":
        from . import decoder

        return decoder.MultiViewDecoder
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
