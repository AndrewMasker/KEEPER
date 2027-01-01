"""Typed, torch-free configuration dataclass for the frozen SmolVLM encoder plugin.

Kept strictly ``torch``-free (and free of ``transformers`` imports) so Hydra
schemas register and validate without importing PyTorch or HuggingFace
dependencies (see AGENTS.md).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from keeper.encoders.config import BaseEncoderConfig

SMOLVLM_MODEL_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"  # default v1 VLM/LLM backbone (docs/keeper_architecture.md)


@dataclass
class SmolVLMConfig(BaseEncoderConfig):
    """Settings for the frozen SmolVLM wrapper (keeper/encoders/smolvlm/model.py).

    Defaults target ``HuggingFaceTB/SmolVLM-256M-Instruct`` truncated at 50%
    depth (layer 15 of 30). Works identically for drop-in SmolVLM checkpoints
    such as ``SmolVLM-500M-Instruct`` or ``SmolVLM2`` by overriding
    ``model_id`` and ``text_layers``.
    """

    name: str = "smolvlm"                                         # encoder plugin name under keeper/encoders/smolvlm/
    model_id: str = SMOLVLM_MODEL_ID                              # HuggingFace repo ID (cached locally after first download)
    text_layers: list[int] = field(default_factory=lambda: [15])  # 1-indexed LLM layer taps (15 = 50% depth on SmolVLM-256M)

    def __post_init__(self) -> None:
        """Validate shared encoder settings and enforce ``name == 'smolvlm'``."""
        super().__post_init__()
        if self.name != "smolvlm":                                # prevent accidental cross-plugin config mismatch
            raise ValueError(f"SmolVLMConfig.name must be 'smolvlm'; got {self.name!r}")
