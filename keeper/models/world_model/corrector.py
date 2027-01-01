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
        self.d_K = d_K                                                          # knowledge slot width (needed to scale manifold noise sigma)
        self.norm_name = norm                                                   # idempotent norm name ("layernorm" | "rmsnorm" | "sphericalnorm")
        self.noise_scale = noise_scale                                          # dimensionless train-time noise ratio (information price on C)
        K_noise_sigma(noise_scale, norm, d_K)                                   # validate noise_scale, norm, and d_K eagerly at construction
        self.n_glob = n_glob                                                    # number of global observation tokens mixed with K slots

        # Stage 1 (Look): K_hat + slot_emb queries multi-view observation tokens.
        self.perception_readout = MultiViewPerceptionReadout(                   # cross-attention readout producing z_obs and z_glob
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

        # Stage 2 (Correct): fuse each (k_hat^i, z_obs^i) pair, anchor with slot_emb, and mix with globals.
        self.pair_proj = nn.Linear(2 * d_K, d_K)                                # (B, n_K, 2 * d_K) -> (B, n_K, d_K) fuses predicted slot with readout
        self.glob_emb = nn.Parameter(torch.randn(1, n_glob, d_K) * 0.02)        # (1, n_glob, d_K) learned role offset for global observation tokens
        self.transformer = Transformer(                                         # joint self-attention across paired slots and global cues
            dim=d_K, depth=depth, n_heads=n_heads_corrector,                    # operates at full knowledge slot width d_K
            hidden_ratio=hidden_ratio, dropout=dropout, qk_norm=qk_norm,        # MLP expansion, dropout, and QK-Norm settings
        )

        # Zero-initialized output projection so delta_K = 0 at init (C starts as identity on K_hat).
        self.out_proj = nn.Linear(d_K, d_K)                                     # (B, n_K, d_K) -> (B, n_K, d_K) residual belief correction
        nn.init.zeros_(self.out_proj.weight)                                    # zero weights ensure delta_K = 0 before training
        nn.init.zeros_(self.out_proj.bias)                                      # zero bias completes exact identity initialization

        # Stage 3 (Normalize): idempotent projection back onto K's manifold.
        self.norm = make_K_norm(name=norm, d_K=d_K)                             # idempotent per-token norm applied after K_hat + delta_K

    @property
    def sigma(self) -> float:
        """Per-coordinate Gaussian noise std derived from ``noise_scale``, ``norm_name``, and ``d_K``."""
        return K_noise_sigma(self.noise_scale, self.norm_name, self.d_K)        # convert dimensionless noise_scale into active norm's coordinate std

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
        if K.ndim != 3:                                                         # reject unbatched or malformed belief tensors
            raise ValueError(f"expected 3D K (B, n_K, d_K), got shape {tuple(K.shape)}")

        # Stage 1 (Look): query the multi-view sensor pool with slot-anchored K_hat and learned global queries.
        z_obs, z_glob, attn = self.perception_readout(                          # z_obs: (B, n_K, d_K), z_glob: (B, n_glob, d_K), attn: optional weights
            K, obs, slot_emb=slot_emb, camera_indices=camera_indices, return_attn=return_attn,
        )

        # Stage 2 (Correct): fuse each (K_hat, z_obs) slot pair, anchor identities, and refine with global tokens.
        K_tokens = self.pair_proj(torch.cat([K, z_obs], dim=-1))                # (B, n_K, 2 * d_K) -> (B, n_K, d_K) per-slot prediction-vs-evidence fusion
        if slot_emb is not None:                                                # anchor slot identity at transformer input only (never in residual skip)
            K_tokens = K_tokens + slot_emb                                      # (B, n_K, d_K) slot-anchored input tokens
        glob_tokens = z_glob + self.glob_emb                                    # (B, n_glob, d_K) tag global readouts before mixing with K slots

        mark_cudagraph_step(self.transformer)                                   # mark step boundary so compiled CUDA graphs do not alias buffers
        x = self.transformer(torch.cat([K_tokens, glob_tokens], dim=1))         # (B, n_K + n_glob, d_K) joint refinement across slots and globals

        delta_K, _ = x.split([K.shape[1], self.n_glob], dim=1)                  # keep the n_K knowledge rows and discard global token outputs
        delta_K = self.out_proj(delta_K)                                        # (B, n_K, d_K) residual correction; starts at 0 before training

        # Stage 3 (Normalize): skip raw K (no slot_emb) and normalize before noise so radial inflation cannot shrink sigma.
        K_mean = self.norm(K + delta_K)                                         # (B, n_K, d_K) noiseless corrected mean on K's manifold
        if self.training and self.sigma > 0.0:                                  # inject train-time manifold noise (eval mode is always deterministic)
            noise = torch.randn(K_mean.shape, device=K_mean.device, dtype=K_mean.dtype, generator=generator)  # (B, n_K, d_K) unit Gaussian noise
            K_next = self.norm(K_mean + self.sigma * noise)                     # (B, n_K, d_K) re-project noisy correction back onto manifold
        else:
            K_next = K_mean                                                     # eval or zero-noise path uses the exact noiseless mean

        z = {"z_obs": z_obs, "z_glob": z_glob, "attn": attn}                    # bundle perception readouts for var_floor loss and diagnostics
        return K_next, delta_K, z                                               # return updated belief, raw delta (for K_rep), and readout dict
