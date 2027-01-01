"""Minimal reference Policy plugin (``mlp_policy``) implementing the ``Policy`` contract.

Mean-pools ``K`` and masked ``G_llm`` through a small 2-layer GELU MLP to
predict one normalized action chunk ``(B, frameskip, action_dim)``. Kept
intentionally simple as both a fast smoke-test baseline for the full Stage-2/3
and planning pipeline and a worked template for implementing richer policies
(such as Conditional Flow Matching in ``keeper/models/policies/flow_policy/``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from omegaconf import OmegaConf
import torch
from torch import nn

from .config import MLPPolicyConfig


class MLPPolicy(nn.Module):
    """Lightweight mean-pooling MLP reference policy implementing ``Policy``."""

    def __init__(self, cfg: MLPPolicyConfig | None = None):
        """Build the pooled-feature MLP head from ``cfg``."""
        super().__init__()
        self.cfg = cfg = MLPPolicyConfig() if cfg is None else cfg
        in_dim = cfg.d_K + cfg.text_dim
        out_dim = cfg.frameskip * cfg.action_dim
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, cfg.d_hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_hidden, cfg.d_hidden),
            nn.GELU(),
            nn.Linear(cfg.d_hidden, out_dim),
        )

    @classmethod
    def from_config(cls, cfg: MLPPolicyConfig | Mapping[str, Any]) -> "MLPPolicy":
        """Build ``MLPPolicy`` from an ``MLPPolicyConfig`` or mapping, rejecting unknown keys."""
        if isinstance(cfg, MLPPolicyConfig):
            return cls(cfg)
        resolved = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(MLPPolicyConfig), dict(cfg)))
        return cls(resolved)

    def _predict_mean(self, K: torch.Tensor, G_llm: torch.Tensor, G_mask: torch.Tensor) -> torch.Tensor:
        """``(K, G_llm, G_mask) -> (B, frameskip, action_dim)`` mean action chunk."""
        B = K.shape[0]
        k_pool = K.mean(dim=1)                                    # (B, d_K)
        # Average over tapped layers, then masked-average over valid text tokens.
        g_avg = G_llm.mean(dim=1)                                 # (B, L_g, text_dim)
        w = G_mask.to(dtype=g_avg.dtype).unsqueeze(-1)            # (B, L_g, 1)
        g_pool = (g_avg * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)  # (B, text_dim)
        flat = self.net(torch.cat([k_pool, g_pool], dim=-1))      # (B, frameskip * action_dim)
        return flat.reshape(B, self.cfg.frameskip, self.cfg.action_dim)

    def loss(
        self,
        K: torch.Tensor,
        G_llm: torch.Tensor,
        G_mask: torch.Tensor,
        action: torch.Tensor,
        *,
        weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Weighted MSE action-chunk loss in float32 (unweighted when ``weights is None``)."""
        pred = self._predict_mean(K, G_llm, G_mask).float()       # (B, frameskip, action_dim)
        per_sample = (pred - action.float()).pow(2).mean(dim=(-2, -1))  # (B,)
        if weights is not None:
            w = weights.float()
            loss = (per_sample * w).sum() / w.sum().clamp(min=1e-6)
        else:
            loss = per_sample.mean()
        return loss, {"L_policy": loss}

    @torch.no_grad()
    def sample(
        self,
        K: torch.Tensor,
        G_llm: torch.Tensor,
        G_mask: torch.Tensor,
        *,
        noise: torch.Tensor | None = None,
        noise_scale: float = 1.0,
    ) -> torch.Tensor:
        """Sample normalized action chunks ``(B, frameskip, action_dim)`` with optional Gaussian noise."""
        mean = self._predict_mean(K, G_llm, G_mask)
        std = self.cfg.sample_std * float(noise_scale)
        if std <= 0.0:
            return mean
        eps = torch.randn_like(mean) if noise is None else noise.to(device=mean.device, dtype=mean.dtype)
        return mean + std * eps
