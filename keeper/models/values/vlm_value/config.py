"""Typed, torch-free configuration dataclass for KEEPER's Perceiver HL-Gauss Value Tower (``vlm_value``)."""

from __future__ import annotations

from dataclasses import dataclass

from keeper.models.values.base import BaseValueConfig


@dataclass
class VLMValueConfig(BaseValueConfig):
    """Settings for ``VLMValueHead`` (docs/keeper_architecture.md §3.7 & docs/keeper_training.md §4)."""

    name: str = "vlm_value"                                       # plugin name under keeper/models/values/vlm_value/
    d_V: int = 256                                                # Value Tower query width; divisible by n_heads
    n_q_V: int = 8                                                # learned value queries q_val
    depth: int = 3                                                # number of Perceiver (cross-attn + self-attn + MLP) blocks
    n_heads: int = 8                                              # attention heads; must divide d_V
    hidden_ratio: float = 4.0                                     # MLP expansion factor
    dropout: float = 0.1                                          # dropout rate inside Value Tower blocks
    qk_norm: bool = True                                          # per-head RMSNorm on Q and K
    n_bins: int = 51                                              # HL-Gauss uniform bins spanning [0, 1]
    hl_sigma_ratio: float = 0.75                                  # Gaussian smoothing sigma = hl_sigma_ratio * bin_width
    n_ensemble: int = 1                                           # 1 = single tower; >1 = M towers sharing one H_vlm pass
    ensemble_beta: float = 1.0                                    # conservative score penalty mu_V - beta * sigma_V
    bootstrap_prob: float = 0.8                                   # per-tower minibatch bootstrap mask probability (n_ensemble > 1)

    def __post_init__(self) -> None:
        """Validate dimensions, HL-Gauss bin settings, and ensemble parameters."""
        super().__post_init__()
        if self.name != "vlm_value":
            raise ValueError(f"VLMValueConfig.name must be 'vlm_value'; got {self.name!r}")
        if self.d_V < 1 or self.n_heads < 1 or self.d_V % self.n_heads != 0:
            raise ValueError(f"value.d_V ({self.d_V}) must be divisible by value.n_heads ({self.n_heads})")
        if self.n_q_V < 1 or self.depth < 1:
            raise ValueError(f"value.n_q_V ({self.n_q_V}) and value.depth ({self.depth}) must be >= 1")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"value.dropout must be in [0, 1); got {self.dropout}")
        if self.n_bins < 2:
            raise ValueError(f"value.n_bins must be >= 2; got {self.n_bins}")
        if self.hl_sigma_ratio <= 0.0:
            raise ValueError(f"value.hl_sigma_ratio must be > 0; got {self.hl_sigma_ratio}")
        if self.n_ensemble < 1:
            raise ValueError(f"value.n_ensemble must be >= 1; got {self.n_ensemble}")
        if self.ensemble_beta < 0.0:
            raise ValueError(f"value.ensemble_beta must be >= 0; got {self.ensemble_beta}")
        if not 0.0 < self.bootstrap_prob <= 1.0:
            raise ValueError(f"value.bootstrap_prob must be in (0, 1]; got {self.bootstrap_prob}")
