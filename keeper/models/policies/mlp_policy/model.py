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
        self.cfg = cfg = MLPPolicyConfig() if cfg is None else cfg            # fall back to default config dataclass when omitted
        in_dim = cfg.d_K + cfg.text_dim                                       # concatenated width of pooled belief K and text G_llm
        out_dim = cfg.frameskip * cfg.action_dim                              # flattened chunk size (frameskip steps x action_dim)
        # Two-layer GELU MLP mapping pooled [K, G_llm] into a flattened normalized action chunk.
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),                                             # balance belief and text scales before linear mixing
            nn.Linear(in_dim, cfg.d_hidden),                                  # (B, d_K + text_dim) -> (B, d_hidden)
            nn.GELU(),                                                        # smooth nonlinearity
            nn.Dropout(cfg.dropout),                                          # regularize hidden features during training
            nn.Linear(cfg.d_hidden, cfg.d_hidden),                            # (B, d_hidden) -> (B, d_hidden) hidden refinement
            nn.GELU(),                                                        # smooth nonlinearity
            nn.Linear(cfg.d_hidden, out_dim),                                 # (B, d_hidden) -> (B, frameskip * action_dim)
        )

    @classmethod
    def from_config(cls, cfg: MLPPolicyConfig | Mapping[str, Any]) -> "MLPPolicy":
        """Build ``MLPPolicy`` from an ``MLPPolicyConfig`` or mapping, rejecting unknown keys."""
        if isinstance(cfg, MLPPolicyConfig):                                  # already a validated dataclass; construct directly
            return cls(cfg)
        resolved = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(MLPPolicyConfig), dict(cfg)))  # strict schema merge rejects unknown keys
        return cls(resolved)

    def _predict_mean(self, K: torch.Tensor, G_llm: torch.Tensor, G_mask: torch.Tensor) -> torch.Tensor:
        """``(K, G_llm, G_mask) -> (B, frameskip, action_dim)`` mean action chunk."""
        B = K.shape[0]                                                        # batch size
        k_pool = K.mean(dim=1)                                                # (B, n_K, d_K) -> (B, d_K) mean-pool knowledge slots
        # Average over tapped layers, then masked-average over valid (non-pad) text tokens.
        g_avg = G_llm.mean(dim=1)                                             # (B, n_taps, L_g, text_dim) -> (B, L_g, text_dim)
        w = G_mask.to(dtype=g_avg.dtype).unsqueeze(-1)                        # (B, L_g, 1) binary mask matching feature dtype
        g_pool = (g_avg * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)         # (B, text_dim) masked mean; clamp guards empty prompts
        flat = self.net(torch.cat([k_pool, g_pool], dim=-1))                  # (B, d_K + text_dim) -> (B, frameskip * action_dim)
        return flat.reshape(B, self.cfg.frameskip, self.cfg.action_dim)       # (B, frameskip, action_dim) in normalized action units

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
        # Compute per-sample action-chunk MSE in float32 for numerical stability under bf16 autocast.
        pred = self._predict_mean(K, G_llm, G_mask).float()                   # (B, frameskip, action_dim) float32 predicted chunk
        per_sample = (pred - action.float()).pow(2).mean(dim=(-2, -1))        # (B,) float32 MSE over chunk steps and action dims
        # Apply optional per-sample weights (e.g. Stage-3b AWR or success filtering), normalized by weight sum.
        if weights is not None:                                               # weighted regression path
            w = weights.float()                                               # (B,) float32 sample weights
            loss = (per_sample * w).sum() / w.sum().clamp(min=1e-6)           # scalar weighted MSE; clamp guards all-zero weights
        else:
            loss = per_sample.mean()                                          # scalar unweighted MSE across batch
        return loss, {"L_policy": loss}                                       # total loss + logging dict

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
        mean = self._predict_mean(K, G_llm, G_mask)                           # (B, frameskip, action_dim) deterministic mean chunk
        std = self.cfg.sample_std * float(noise_scale)                        # effective Gaussian exploration std
        if std <= 0.0:                                                        # deterministic mode: skip noise draw
            return mean
        eps = torch.randn_like(mean) if noise is None else noise.to(device=mean.device, dtype=mean.dtype)  # (B, frameskip, action_dim) unit noise
        return mean + std * eps                                               # (B, frameskip, action_dim) sampled normalized chunk
