"""Proprioception readout head D_prop on K: o_hat_prop = D_prop(K) (see docs/keeper_architecture.md §3.5).

Reads the robot's normalized proprioception vector out of the knowledge tokens
``K`` using a learned content query and a shallow cross-attention transformer.
"""

from __future__ import annotations

import torch
from torch import nn

from keeper.models.blocks import Transformer, mark_cudagraph_step


class ProprioReadout(nn.Module):
    """Learned-query proprioception head D_prop: ``K (B, n_K, d_K) -> (B, d_proprio)``."""

    def __init__(
        self,
        *,
        d_prop: int,
        depth: int,
        n_heads: int,
        d_K: int,
        d_proprio: int,
        hidden_ratio: float = 4.0,
        dropout: float = 0.0,
        qk_norm: bool = True,
    ):
        """Build the learned query, cross-attention transformer, and linear projection."""
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, d_prop) * 0.02)     # (1, 1, d_prop) learned content query
        self.transformer = Transformer(
            dim=d_prop, depth=depth, n_heads=n_heads,
            d_x_kv=d_K, hidden_ratio=hidden_ratio, dropout=dropout, qk_norm=qk_norm,
        )
        self.head = nn.Linear(d_prop, d_proprio)                        # (B, d_prop) -> (B, d_proprio)

    def forward(self, K: torch.Tensor) -> torch.Tensor:
        """Read normalized proprioception ``(B, d_proprio)`` from knowledge tokens ``(B, n_K, d_K)``."""
        if K.ndim != 3:
            raise ValueError(f"expected 3D K (B, n_K, d_K), got shape {tuple(K.shape)}")
        q = self.query.expand(K.shape[0], -1, -1)                       # (B, 1, d_prop) view
        mark_cudagraph_step(self.transformer)
        y = self.transformer(x_q=q, x_kv=K)                             # (B, 1, d_prop)
        return self.head(y.squeeze(1))                                  # (B, d_proprio)
