"""Policy protocol and torch-free base configuration for swappable KEEPER policies.

Every policy plugin lives under ``keeper/models/policies/<name>/`` and stays
completely free of world-model loading, rollout extraction, text-embedding
caching, and checkpoint filtering—all of that lives in
``keeper/models/policy_train/`` (for training) and ``keeper/agent.py`` (for
inference/planning).

Implementing a new policy (for example Conditional Flow Matching, Diffusion,
or ACT) requires just two methods on an ``nn.Module``:

    loss(K, G_llm, G_mask, action, *, weights=None) -> (loss, parts)
    sample(K, G_llm, G_mask, *, noise=None, noise_scale=1.0) -> action_chunk

Kept strictly ``torch``-free so Hydra schemas register without importing
PyTorch (see AGENTS.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:                                                 # type hints only; stays torch-free at runtime
    import torch


@dataclass
class BasePolicyConfig:
    """Shared dimensions inherited by every policy plugin under ``keeper/models/policies/<name>/``."""

    name: str = ""                                                # policy plugin name under keeper/models/policies/<name>/
    d_K: int = 256                                                # knowledge slot width from WorldModel
    text_dim: int = 576                                           # cached LLM text feature width from VLMEncoder
    n_taps: int = 1                                               # number of LLM layers in G_llm along axis 1
    action_dim: int = 7                                           # single env step action width
    frameskip: int = 4                                            # chunk length L_step aligned 1:1 with one P step

    def __post_init__(self) -> None:
        """Validate plugin name and positive tensor dimensions."""
        if not self.name:
            raise ValueError("policy.name must be a non-empty policy plugin name")
        if self.d_K < 1 or self.text_dim < 1 or self.n_taps < 1:
            raise ValueError("policy d_K, text_dim, and n_taps must be >= 1")
        if self.action_dim < 1 or self.frameskip < 1:
            raise ValueError("policy action_dim and frameskip must be >= 1")


@runtime_checkable
class Policy(Protocol):
    """Duck-typed contract every policy plugin under ``keeper/models/policies/<name>/`` implements.

    Units at the boundary:
        - ``K``: on-manifold knowledge tokens ``(B, n_K, d_K)`` from ``WorldModel``
          (either closed-loop filtered ``K_t`` or open-loop imagined ``K_hat``).
        - ``G_llm``: cached frozen LLM text hidden states ``(B, n_taps, L_g, text_dim)``
          with boolean validity mask ``G_mask`` ``(B, L_g)`` (``True`` = valid token).
        - ``action``: quantile-normalized chunk ``(B, frameskip, action_dim)`` in
          ``[-action_clip, action_clip]`` (from ``DatasetStats.normalize_actions``).
    """

    cfg: BasePolicyConfig

    def loss(
        self,
        K: torch.Tensor,
        G_llm: torch.Tensor,
        G_mask: torch.Tensor,
        action: torch.Tensor,
        *,
        weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute scalar float32 training loss and diagnostic dict.

        Args:
            K: ``(B, n_K, d_K)`` belief states.
            G_llm: ``(B, n_taps, L_g, text_dim)`` cached text features.
            G_mask: ``(B, L_g)`` boolean validity mask (``True`` = attend, ``False`` = pad).
            action: ``(B, frameskip, action_dim)`` normalized ground-truth action chunks.
            weights: optional ``(B,)`` non-negative float32 per-sample weights for
                Stage-3b AWR / Expert Iteration (``None`` = unweighted Stage-2 BC).
        """
        ...

    def sample(
        self,
        K: torch.Tensor,
        G_llm: torch.Tensor,
        G_mask: torch.Tensor,
        *,
        noise: torch.Tensor | None = None,
        noise_scale: float = 1.0,
    ) -> torch.Tensor:
        """Sample one normalized action chunk ``(B, frameskip, action_dim)`` per state in ``K``.

        Args:
            K: ``(B, n_K, d_K)`` current or imagined belief states.
            G_llm: ``(B, n_taps, L_g, text_dim)`` cached text features.
            G_mask: ``(B, L_g)`` boolean validity mask.
            noise: optional ``(B, frameskip, action_dim)`` latent noise tensor
                (for repeatable sampling or future latent-noise CEM).
            noise_scale: scale factor on stochasticity (``0.0`` = deterministic mean,
                ``1.0`` = default prior sampling).
        """
        ...
