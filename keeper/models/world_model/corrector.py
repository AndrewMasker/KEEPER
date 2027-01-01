"""Correction model C for KEEPER: (K_{t+1}, delta_K, z) = C(K_hat_{t+1}, O_{t+1}) (see docs/keeper_architecture.md §3.4).

Ported from K-WM's ``Corrector`` with multi-view perception readout and
input-side ``slot_emb`` anchoring:

    (K_hat, obs, slot_emb)         -> MultiViewPerceptionReadout -> z_obs (B, n_K, d_K), z_glob (B, n_glob, d_K)
    pair_proj([K_hat, z_obs])      + slot_emb                    -> K_tokens    (B, n_K, d_K)
    z_glob + glob_emb                                            -> glob_tokens (B, n_glob, d_K)
    cat([K_tokens, glob_tokens])   -> Transformer                -> x           (B, n_K + n_glob, d_K)
    slice first n_K -> out_proj    -> delta_K                    -> (B, n_K, d_K) (zero-initialized)
    norm(K_hat + delta_K)          -> K_mean (raw K_hat skip, NO slot_emb!)
    train noise + re-norm          -> K_next (B, n_K, d_K)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torch import nn

from keeper.models.blocks import K_noise_sigma, Transformer, make_K_norm, mark_cudagraph_step

from .perception import MultiViewPerceptionReadout


class Corrector(nn.Module):
    """KEEPER correction model C: ``(K_hat_{t+1}, O_{t+1}, slot_emb) -> (K_{t+1}, delta_K, z)``."""

    def __init__(
        self,
        *,
        d_obs: int,
        n_glob: int,
        d_K: int,
        n_heads_perception: int,
        num_cameras: int,
        n_patches: int,
        d_pos: int,
        d_viz: int,
        n_proprio: int,
        d_proprio: int,
        depth: int,
        n_heads_corrector: int,
        norm: str,
        hidden_ratio: float = 4.0,
        dropout: float = 0.0,
        noise_scale: float = 0.0,
        qk_norm: bool = True,
    ):
        """Build multi-view perception readout, pair/global projections, transformer, zero-init head, and K norm."""
        super().__init__()
        self.d_K = d_K
        self.norm_name = norm
        self.noise_scale = noise_scale
        K_noise_sigma(noise_scale, norm, d_K)                           # validate noise_scale, norm, and d_K eagerly
        self.n_glob = n_glob

        # Stage 1 (Look): K_hat + slot_emb queries multi-view observation tokens.
        self.perception_readout = MultiViewPerceptionReadout(
            d_obs=d_obs,
            n_glob=n_glob,
            d_K=d_K,
            n_heads=n_heads_perception,
            num_cameras=num_cameras,
            n_patches=n_patches,
            d_pos=d_pos,
            d_viz=d_viz,
            n_proprio=n_proprio,
            d_proprio=d_proprio,
            norm=norm,
            qk_norm=qk_norm,
        )

        # Stage 2 (Correct): fuse each (k_hat^i, z_obs^i) pair, anchor with slot_emb, mix with globals.
        self.pair_proj = nn.Linear(2 * d_K, d_K)                        # [k_hat^i | z_obs^i] -> d_K
        self.glob_emb = nn.Parameter(torch.randn(1, n_glob, d_K) * 0.02)
        self.transformer = Transformer(
            dim=d_K, depth=depth, n_heads=n_heads_corrector,
            hidden_ratio=hidden_ratio, dropout=dropout, qk_norm=qk_norm,
        )

        # Zero-initialized output projection so delta_K = 0 at init (C starts as identity on K_hat).
        self.out_proj = nn.Linear(d_K, d_K)                             # (B, n_K, d_K) -> (B, n_K, d_K)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        # Stage 3 (Normalize): idempotent projection back onto K's manifold.
        self.norm = make_K_norm(name=norm, d_K=d_K)

    @property
    def sigma(self) -> float:
        """Per-coordinate Gaussian noise std derived from ``noise_scale``, ``norm_name``, and ``d_K``."""
        return K_noise_sigma(self.noise_scale, self.norm_name, self.d_K)

    def forward(
        self,
        K: torch.Tensor,
        obs: Mapping[str, torch.Tensor | None],
        slot_emb: torch.Tensor | None = None,
        *,
        camera_indices: Sequence[int] | None = None,
        return_attn: bool = False,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor | None]]:
        """Correct predicted belief ``K`` using single-frame multi-view observation ``obs``."""
        if K.ndim != 3:
            raise ValueError(f"expected 3D K (B, n_K, d_K), got shape {tuple(K.shape)}")

        z_obs, z_glob, attn = self.perception_readout(
            K, obs, slot_emb=slot_emb, camera_indices=camera_indices, return_attn=return_attn,
        )

        K_tokens = self.pair_proj(torch.cat([K, z_obs], dim=-1))        # (B, n_K, d_K), paired in place
        if slot_emb is not None:
            K_tokens = K_tokens + slot_emb                              # anchor slot identity at transformer input only
        glob_tokens = z_glob + self.glob_emb                            # (B, n_glob, d_K)

        mark_cudagraph_step(self.transformer)
        x = self.transformer(torch.cat([K_tokens, glob_tokens], dim=1))  # (B, n_K + n_glob, d_K)

        delta_K, _ = x.split([K.shape[1], self.n_glob], dim=1)          # keep the n_K knowledge rows
        delta_K = self.out_proj(delta_K)                                # (B, n_K, d_K); starts at 0 before training

        # Raw K skip (without slot_emb), normalized BEFORE noise so radial inflation cannot shrink sigma.
        K_mean = self.norm(K + delta_K)                                 # (B, n_K, d_K) noiseless corrected mean
        if self.training and self.sigma > 0.0:
            noise = torch.randn(K_mean.shape, device=K_mean.device, dtype=K_mean.dtype, generator=generator)
            K_next = self.norm(K_mean + self.sigma * noise)             # re-project onto K's normalized manifold
        else:
            K_next = K_mean

        z = {"z_obs": z_obs, "z_glob": z_glob, "attn": attn}
        return K_next, delta_K, z
