"""Torch-free configuration dataclass for the minimal ``mlp_policy`` reference baseline."""

from __future__ import annotations

from dataclasses import dataclass

from keeper.models.policies.base import BasePolicyConfig


@dataclass
class MLPPolicyConfig(BasePolicyConfig):
    """Settings for the lightweight mean-pooling MLP reference policy (for smoke tests & scaffolding)."""

    name: str = "mlp_policy"                                      # plugin name under keeper/models/policies/mlp_policy/
    d_hidden: int = 256                                           # hidden width of the 2-layer MLP
    dropout: float = 0.0                                          # dropout rate between MLP layers
    sample_std: float = 0.1                                       # Gaussian exploration std added during sample()

    def __post_init__(self) -> None:
        """Validate plugin name, hidden width, dropout, and sample std."""
        super().__post_init__()
        if self.name != "mlp_policy":
            raise ValueError(f"MLPPolicyConfig.name must be 'mlp_policy'; got {self.name!r}")
        if self.d_hidden < 1:
            raise ValueError(f"policy.d_hidden must be >= 1; got {self.d_hidden}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"policy.dropout must be in [0, 1); got {self.dropout}")
        if self.sample_std < 0.0:
            raise ValueError(f"policy.sample_std must be >= 0; got {self.sample_std}")
