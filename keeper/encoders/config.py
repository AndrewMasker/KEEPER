"""Encoder-agnostic, torch-free base configuration dataclass for KEEPER's VLM plugins.

Kept strictly ``torch``-free (and free of ``transformers`` imports) so Hydra
schemas register and validate without importing PyTorch or HuggingFace
dependencies (see AGENTS.md).

Concrete encoder schemas (such as ``SmolVLMConfig`` in
keeper/encoders/smolvlm/config.py) inherit ``BaseEncoderConfig``, set their
plugin ``name``, default ``model_id``, and default ``text_layers``, and add
any encoder-specific knobs.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class BaseEncoderConfig:
    """Shared settings inherited by every frozen VLM plugin under ``keeper/encoders/<name>/``.

    ``text_layers`` chooses which 1-indexed LLM transformer layer(s) are
    returned by ``encode_text`` and ``encode_multimodal`` (shape
    ``(B, len(text_layers), L, text_dim)``).

    ``load_lm_head`` is orthogonal to ``text_layers`` and affects only the
    in-memory instance — never the HuggingFace cache or any trained checkpoint:
    - ``load_lm_head=False`` (default for training/planning): implementations
      may physically drop layers past ``max(text_layers)`` and ``lm_head`` to
      save VRAM and compute.
    - ``load_lm_head=True`` (VQA decode probes, smoke test CLIs): full LLM
      depth and ``lm_head`` stay loaded for ``generate_from_tokens`` while
      ``encode_text`` / ``encode_multimodal`` return the exact same
      ``text_layers`` taps.
    """

    name: str = ""                                                # encoder plugin name under keeper/encoders/<name>/
    model_id: str = ""                                            # HuggingFace repo ID or local checkpoint directory
    text_layers: list[int] = field(default_factory=list)          # 1-indexed LLM layer taps (concrete plugins set default)
    load_vision: bool = True                                      # keep vision tower + projector for encode_images
    load_text: bool = True                                        # keep text backbone for encode_text / encode_multimodal
    load_lm_head: bool = False                                    # keep full LLM + lm_head for generate_from_tokens

    def __post_init__(self) -> None:
        """Validate plugin name, model ID, submodule flags, and 1-indexed ``text_layers`` at construction."""
        if not self.name:                                         # must match a plugin under keeper/encoders/<name>/
            raise ValueError("encoder.name must be a non-empty encoder plugin name")
        if not self.model_id:                                     # must name a HuggingFace repo or local directory
            raise ValueError("encoder.model_id must be non-empty")
        if not self.load_vision and not self.load_text:           # nothing would be loaded
            raise ValueError("at least one of load_vision or load_text must be True")
        if self.load_lm_head and not self.load_text:              # generation requires the text transformer
            raise ValueError("load_lm_head=True requires load_text=True")
        if self.load_text:
            if not self.text_layers:                              # must tap at least one layer when text is loaded
                raise ValueError("encoder.text_layers must be a non-empty list of 1-indexed layer numbers")
            if any(isinstance(i, bool) or not isinstance(i, int) or i < 1 for i in self.text_layers):
                raise ValueError(f"encoder.text_layers must contain positive integers (>= 1); got {self.text_layers!r}")
            if list(self.text_layers) != sorted(set(self.text_layers)):
                raise ValueError(f"encoder.text_layers must be strictly increasing without duplicates; got {self.text_layers!r}")
