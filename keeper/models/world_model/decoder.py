"""Multi-view visual token decoder D_vis on K: O_hat_vlm = D_vis(K) (see docs/keeper_architecture.md §3.5).

Decodes all ``num_cameras * n_patches`` VLM visual tokens from ``K`` in one
pass (no patch subsampling needed with compact 64-token/cam VLM grids):

    PatchPositionEmbedding() (1, 1, n_patches, d_dec) + cam_emb (1, n_cam, 1, d_dec)
      -> queries (B, n_cam * n_patches, d_dec)
      -> Transformer(x_q=queries, x_kv=K)   (cross-attention only, no self-attention)
      -> visual_head -> (B, n_cam, n_patches, d_viz)

Scale convention (critical for frozen VLM evaluation):
    ``MultiViewDecoder`` predicts **dataset-standardized** visual tokens
    ``(O_vlm - vlm_mean) / vlm_std`` so Stage-1 MSE starts near O(1).
    ``WorldModel.decode_visual_raw(K)`` un-standardizes back to the frozen
    VLM's raw projector scale before calling ``encoder.encode_multimodal`` or
    ``encoder.generate_from_tokens``.
"""

from __future__ import annotations

import torch
from torch import nn

from keeper.models.blocks import PatchPositionEmbedding, Transformer, mark_cudagraph_step


class MultiViewDecoder(nn.Module):
    """Multi-view visual token decoder D_vis: ``K (B, n_K, d_K) -> (B, num_cameras, n_patches, d_viz)``."""

    def __init__(
        self,
        *,
        d_dec: int,
        depth: int,
        n_heads: int,
        d_K: int,
        num_cameras: int,
        n_patches: int,
        d_pos: int,
        d_viz: int,
        hidden_ratio: float = 4.0,
        dropout: float = 0.0,
        qk_norm: bool = True,
    ):
        """Build patch + camera query embeddings, cross-attention stack, and linear output head."""
        super().__init__()
        if num_cameras < 1:
            raise ValueError(f"num_cameras must be >= 1; got {num_cameras}")
        self.num_cameras = num_cameras
        self.n_patches = n_patches
        self.d_viz = d_viz

        self.visual_emb = PatchPositionEmbedding(d_out=d_dec, n_patches=n_patches, d_pos=d_pos)  # (1, P, d_dec)
        self.cam_emb = nn.Parameter(torch.randn(1, num_cameras, 1, d_dec) * 0.02)                # (1, n_cam, 1, d_dec)
        self.transformer = Transformer(
            dim=d_dec, depth=depth, n_heads=n_heads,
            d_x_kv=d_K, hidden_ratio=hidden_ratio, dropout=dropout, qk_norm=qk_norm,
        )
        self.visual_head = nn.Linear(d_dec, d_viz)                                               # (B, n_cam*P, d_dec) -> d_viz

    def forward(self, K: torch.Tensor) -> torch.Tensor:
        """Decode all cameras' standardized visual tokens ``(B, num_cameras, n_patches, d_viz)`` from ``K``."""
        if K.ndim != 3:
            raise ValueError(f"expected 3D K (B, n_K, d_K), got shape {tuple(K.shape)}")
        B = K.shape[0]
        # Broadcast (1, 1, P, d_dec) + (1, n_cam, 1, d_dec) -> (1, n_cam * P, d_dec) -> (B, n_cam * P, d_dec).
        pos = self.visual_emb().unsqueeze(1)                                                     # (1, 1, P, d_dec)
        queries = (pos + self.cam_emb).flatten(1, 2).expand(B, -1, -1)                           # (B, n_cam * P, d_dec)
        mark_cudagraph_step(self.transformer)
        y = self.transformer(x_q=queries, x_kv=K)                                                # (B, n_cam * P, d_dec)
        out = self.visual_head(y)                                                                # (B, n_cam * P, d_viz)
        return out.unflatten(1, (self.num_cameras, self.n_patches))                              # (B, n_cam, P, d_viz)
