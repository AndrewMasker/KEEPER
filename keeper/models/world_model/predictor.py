"""Prediction model P for KEEPER: K_hat_{t+1} = P(K_t, a_t) (see docs/keeper_architecture.md §3.3).

Ported from K-WM's ``Predictor`` with KEEPER's input-side ``slot_emb``
anchoring:

    a (B, d_a)                     -> Vec2TokensEmbedding -> A (B, n_A, d_K)
    [K + slot_emb, A]              -> concat on dim=1     -> x (B, n_K + n_A, d_K)
    x                              -> Transformer         ->   (B, n_K + n_A, d_K)
    slice first n_K -> out_proj    -> delta_K (B, n_K, d_K)  (zero-initialized)
    norm(K + delta_K)              -> K_mean  (B, n_K, d_K)  (raw K skip, NO slot_emb!)
    train noise + re-norm          -> K_hat   (B, n_K, d_K)

Keeping ``slot_emb`` strictly on the transformer input—never inside the
residual skip ``K + delta_K``—anchors slot identity over arbitrarily long
real-robot rollouts while preserving ``norm(K + 0) = K`` exactly at
initialization.
"""

from __future__ import annotations

import torch
from torch import nn

from keeper.models.blocks import K_noise_sigma, Transformer, Vec2TokensEmbedding, make_K_norm, mark_cudagraph_step


class Predictor(nn.Module):
    """KEEPER task-agnostic dynamics model P: ``(K_t, a_t, slot_emb) -> K_hat_{t+1}``.

    Args (keyword only):
        d_K: knowledge token width (also transformer and action-token width).
        n_A: number of action tokens representing one action chunk (>= 1).
        d_a: flattened action chunk width (``frameskip * action_dim``).
        depth: number of self-attention transformer blocks (>= 1).
        n_heads: attention heads per block; must divide ``d_K``.
        norm: idempotent token norm applied after the residual add
            (``"layernorm" | "rmsnorm" | "sphericalnorm"``).
        hidden_ratio: MLP expansion factor inside ``Transformer``.
        dropout: MLP dropout rate inside ``Transformer``.
        noise_scale: dimensionless train-time manifold noise scale before
            re-normalizing (0 disables; eval mode is always deterministic).
        qk_norm: apply per-head RMSNorm to Q and K inside attention.

    Shapes:
        K:        ``(B, n_K, d_K)``
        a:        ``(B, d_a)``
        slot_emb: ``(1, n_K, d_K)`` (or ``None``)
        Returns:  ``(B, n_K, d_K)``
    """

    def __init__(
        self,
        *,
        d_K: int,
        n_A: int,
        d_a: int,
        depth: int,
        n_heads: int,
        norm: str,
        hidden_ratio: float = 4.0,
        dropout: float = 0.0,
        noise_scale: float = 0.0,
        qk_norm: bool = True,
    ):
        """Build the action embedding, transformer, zero-init residual head, and K norm."""
        super().__init__()
        self.d_K = d_K                                                               # kept for deriving manifold noise sigma from norm + d_K
        self.norm_name = norm                                                        # idempotent norm name ("layernorm" | "rmsnorm" | "sphericalnorm")
        self.noise_scale = noise_scale                                               # dimensionless train-time noise-to-signal ratio on K's manifold
        K_noise_sigma(noise_scale, norm, d_K)                                        # validate noise_scale, norm, and d_K eagerly at construction
        self.n_A = n_A                                                               # number of action tokens concatenated with K during prediction

        # Action-chunk tokenizer and joint self-attention stack over [K + slot_emb, A].
        self.action_emb = Vec2TokensEmbedding(d_token=d_K, n_tokens=n_A, d_vec=d_a)  # (B, d_a) -> (B, n_A, d_K) flattened chunk to action tokens
        self.transformer = Transformer(                                              # joint self-attention mixing belief slots with action tokens
            dim=d_K, depth=depth, n_heads=n_heads,                                   # operates at full knowledge slot width d_K
            hidden_ratio=hidden_ratio, dropout=dropout, qk_norm=qk_norm,             # MLP width, dropout, and QK-Norm settings
        )

        # Zero-initialized output projection so delta_K = 0 at init ("nothing changes" by default).
        self.out_proj = nn.Linear(d_K, d_K)                                          # (B, n_K, d_K) -> (B, n_K, d_K) residual belief update
        nn.init.zeros_(self.out_proj.weight)                                         # zero weights ensure exact identity update before training
        nn.init.zeros_(self.out_proj.bias)                                           # zero bias completes delta_K = 0 initialization

        self.norm = make_K_norm(name=norm, d_K=d_K)                                  # idempotent per-token norm projecting K + delta_K onto manifold

    @property
    def sigma(self) -> float:
        """Per-coordinate Gaussian noise std derived from ``noise_scale``, ``norm_name``, and ``d_K``."""
        return K_noise_sigma(self.noise_scale, self.norm_name, self.d_K)             # convert dimensionless noise_scale into active norm's coordinate std

    def forward(
        self,
        K: torch.Tensor,
        a: torch.Tensor,
        slot_emb: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Roll knowledge tokens ``K`` forward one step under flattened action chunk ``a``."""
        if K.ndim != 3:                                                              # fail loudly on missing batch or token axis
            raise ValueError(f"expected 3D K (B, n_K, d_K), got shape {tuple(K.shape)}")

        # Embed the action chunk, anchor slot identity on the transformer input only, and run joint self-attention.
        A = self.action_emb(a)                                                       # (B, d_a) -> (B, n_A, d_K) quantile-normalized action-chunk tokens
        K_in = K if slot_emb is None else K + slot_emb                               # (B, n_K, d_K) anchor slot identity on transformer input only
        x = torch.cat([K_in, A], dim=1)                                              # (B, n_K + n_A, d_K) joint sequence of belief + action tokens
        mark_cudagraph_step(self.transformer)                                        # mark step boundary so compiled CUDA graphs do not alias buffers
        x = self.transformer(x)                                                      # (B, n_K + n_A, d_K) updated representations after self-attention
        delta_K, _ = x.split([K.shape[1], self.n_A], dim=1)                          # keep the n_K knowledge rows and discard action token outputs
        delta_K = self.out_proj(delta_K)                                             # (B, n_K, d_K) residual belief delta; starts at 0 before training

        # Apply residual skip to raw K (no slot_emb) and normalize before noise so radial inflation cannot shrink sigma.
        K_mean = self.norm(K + delta_K)                                              # (B, n_K, d_K) on-manifold noiseless mean
        if self.training and self.sigma > 0.0:                                       # inject isotropic manifold noise during training only (eval is deterministic)
            noise = torch.randn(K_mean.shape, device=K_mean.device, dtype=K_mean.dtype, generator=generator)  # (B, n_K, d_K) unit Gaussian noise
            return self.norm(K_mean + self.sigma * noise)                            # (B, n_K, d_K) re-project noisy prediction onto K's normalized manifold
        return K_mean
