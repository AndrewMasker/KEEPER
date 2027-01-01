"""Encoder-agnostic protocol for frozen multimodal foundation models in KEEPER.

Kept strictly ``torch``-free (and free of ``transformers`` imports) so schemas,
registries, and lightweight utilities can reference ``VLMEncoder`` without
pulling in PyTorch or HuggingFace dependencies (see AGENTS.md).

How encoder plugins fit into KEEPER::

    keeper/encoders/<name>/
      config.py    torch-free dataclass inheriting BaseEncoderConfig
      model.py     frozen VLMEncoder implementation (eval-locked, no grad)
      __init__.py  exports build(cfg) -> VLMEncoder (lazy-imports model.py)
      __main__.py  optional CLI smoke entry (`python -m keeper.encoders.<name>`)

Everything downstream—offline visual token caching (keeper/data/cache.py),
world models, policy/value trainers, and runtime planning—operates strictly
through this interface and ``keeper.registry.build_encoder``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:                                                 # type hints only; stays torch-free at runtime
    import torch


@runtime_checkable
class VLMEncoder(Protocol):
    """Duck-typed contract every frozen VLM plugin under ``keeper/encoders/<name>/`` implements.

    All implementations stay frozen (``requires_grad=False``) and locked in
    ``.eval()`` mode, and are excluded from ``trainable_state_dict()``
    checkpoints.

    Visual tokens returned by ``encode_images`` (and consumed by
    ``encode_multimodal`` / ``generate_from_tokens``) always live in the
    encoder's **raw projector output scale**; standardization for MSE decoding
    happens strictly inside the world model via ``DatasetStats``.

    Keeping ``visual_dim`` and ``text_dim`` distinct lets the same contract
    cover standard projector-aligned VLMs (where ``visual_dim == text_dim``,
    such as SmolVLM, PaliGemma, or Qwen2.5-VL) as well as future hybrid
    encoders whose vision and text streams differ in width.
    """

    name: str                                                     # matches module name under keeper/encoders/<name>/
    model_id: str                                                 # HuggingFace repo ID or checkpoint tag (saved in cache attrs)
    n_image_tokens: int                                           # fixed visual tokens produced per camera view
    visual_dim: int                                               # feature width of encode_images outputs
    text_dim: int                                                 # feature width of encode_text / encode_multimodal outputs

    @property
    def n_taps(self) -> int:
        """Number of LLM layers returned along axis 1 by ``encode_text`` and ``encode_multimodal``."""
        ...

    def encode_images(self, images: torch.Tensor) -> torch.Tensor:
        """RGB frames ``(..., 3, H, W)`` uint8 ``[0, 255]`` or float ``[0, 1]`` -> ``(..., n_image_tokens, visual_dim)``."""
        ...

    def encode_text(self, texts: str | Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Goal prompt(s) -> ``(features (B, n_taps, L_g, text_dim), valid_mask (B, L_g) bool)``."""
        ...

    def encode_multimodal(
        self,
        vlm_tokens: torch.Tensor,
        texts: str | Sequence[str],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Raw visual tokens ``(B, [n_cam,] n_image_tokens, visual_dim)`` + prompt(s) -> ``((B, n_taps, L_seq, text_dim), mask)``."""
        ...

    def generate_from_tokens(
        self,
        vlm_tokens: torch.Tensor,
        texts: str | Sequence[str],
        *,
        max_new_tokens: int = 64,
    ) -> list[str]:
        """Optional full-depth text generation from raw visual tokens (for Stage-1 VQA decode probes)."""
        ...

    def to(self, *args: Any, **kwargs: Any) -> Any:
        """Move frozen encoder weights to target device/dtype (standard ``nn.Module.to``)."""
        ...
