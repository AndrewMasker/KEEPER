"""Value-head protocol and torch-free base configuration for swappable KEEPER value heads.

Every value plugin lives under ``keeper/models/values/<name>/`` and stays
completely free of world-model loading, rollout extraction, cross-task
negative sampling, and target-return computation (all of that lives in
``keeper/models/value_train/`` and ``keeper/agent.py``).

Kept strictly ``torch``-free so Hydra schemas register without importing
PyTorch (see AGENTS.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:                                                 # type hints only; stays torch-free at runtime
    import torch


@dataclass
class BaseValueConfig:
    """Shared dimensions inherited by every value plugin under ``keeper/models/values/<name>/``."""

    name: str = ""                                                # value plugin name under keeper/models/values/<name>/
    d_K: int = 256                                                # knowledge slot width from WorldModel
    text_dim: int = 576                                           # VLM multimodal hidden state width from VLMEncoder
    n_taps: int = 1                                               # number of LLM layers in H_vlm along axis 1

    def __post_init__(self) -> None:
        """Validate plugin name and positive tensor dimensions."""
        if not self.name:
            raise ValueError("value.name must be a non-empty value plugin name")
        if self.d_K < 1 or self.text_dim < 1 or self.n_taps < 1:
            raise ValueError("value d_K, text_dim, and n_taps must be >= 1")


@runtime_checkable
class ValueHead(Protocol):
    """Duck-typed contract every value plugin under ``keeper/models/values/<name>/`` implements.

    Inputs:
        - ``K``: raw belief tokens ``(B, n_K, d_K)`` (closed-loop or imagined).
        - ``H_vlm``: frozen VLM multimodal hidden states ``(B, n_taps, L_seq, text_dim)``
          produced over ``[unnorm(D_vis(K)), goal_text]``.
        - ``H_mask``: boolean validity mask ``(B, L_seq)`` (``True`` = valid token).
    """

    cfg: BaseValueConfig

    def forward(self, K: torch.Tensor, H_vlm: torch.Tensor, H_mask: torch.Tensor) -> torch.Tensor:
        """Return distributional value logits (e.g. ``(B, n_bins)`` or ``(B, M, n_bins)``)."""
        ...

    def score(self, K: torch.Tensor, H_vlm: torch.Tensor, H_mask: torch.Tensor) -> torch.Tensor:
        """Return float32 scalar planning/evaluation scores ``(B,)``."""
        ...

    def loss(
        self,
        K: torch.Tensor,
        H_vlm: torch.Tensor,
        H_mask: torch.Tensor,
        target: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute float32 scalar training loss against scalar targets ``target (B,)`` in ``[0, 1]``."""
        ...
