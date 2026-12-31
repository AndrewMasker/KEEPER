"""Typed, torch-free configuration dataclass for the frozen SmolVLM encoder (keeper/encoders/smolvlm.py).

Kept strictly ``torch``-free so Hydra schemas register and validate without
importing PyTorch or HuggingFace transformers (see AGENTS.md).
"""

from __future__ import annotations

from dataclasses import dataclass, field

SMOLVLM_MODEL_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"  # default v1 VLM/LLM backbone (docs/keeper_architecture.md)


@dataclass
class SmolVLMConfig:
    """Settings for the frozen SmolVLM-256M wrapper (keeper/encoders/smolvlm.py).

    ``text_layers`` chooses which 1-indexed SmolLM2 transformer layer(s) are
    returned by ``encode_text`` and ``encode_multimodal`` (shape
    ``(B, len(text_layers), L, hidden_dim)``).

    ``load_lm_head`` is orthogonal to ``text_layers`` and only affects the
    in-memory instance — never the HuggingFace cache or any trained checkpoint:
    - When ``load_lm_head=False`` (default for training/planning), upper layers
      past ``max(text_layers)`` and ``lm_head`` are physically dropped to save
      VRAM and compute.
    - When ``load_lm_head=True`` (VQA decode probes, smoke test CLI), all LLM
      layers and ``lm_head`` stay loaded so ``generate_from_tokens`` runs at
      full depth while ``encode_text`` / ``encode_multimodal`` still return the
      exact same ``text_layers`` taps.
    """

    model_id: str = SMOLVLM_MODEL_ID                              # HuggingFace repo ID (cached locally after first download)
    text_layers: list[int] = field(default_factory=lambda: [15])  # 1-indexed LLM layer taps (15 = 50% depth on SmolVLM-256M)
    load_vision: bool = True                                      # keep vision_model + connector for encode_images
    load_text: bool = True                                        # keep text_model for encode_text / encode_multimodal
    load_lm_head: bool = False                                    # keep full LLM + lm_head for generate_from_tokens

    def __post_init__(self) -> None:
        """Validate submodule flags and 1-indexed ``text_layers`` at construction."""
        if not self.model_id:                                     # must name a HuggingFace repo or local directory
            raise ValueError("smolvlm.model_id must be non-empty")
        if not self.load_vision and not self.load_text:           # nothing would be loaded
            raise ValueError("at least one of load_vision or load_text must be True")
        if self.load_lm_head and not self.load_text:              # generation requires the text transformer
            raise ValueError("load_lm_head=True requires load_text=True")
        if self.load_text:
            if not self.text_layers:                              # must tap at least one layer when text is loaded
                raise ValueError("smolvlm.text_layers must be a non-empty list of 1-indexed layer numbers")
            if any(isinstance(i, bool) or not isinstance(i, int) or i < 1 for i in self.text_layers):
                raise ValueError(f"smolvlm.text_layers must contain positive integers (>= 1); got {self.text_layers!r}")
            if list(self.text_layers) != sorted(set(self.text_layers)):
                raise ValueError(f"smolvlm.text_layers must be strictly increasing without duplicates; got {self.text_layers!r}")
