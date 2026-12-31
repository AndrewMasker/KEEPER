"""Shared transformer, normalization, and embedding building blocks for KEEPER.

This package is a library shared across KEEPER's world model (P, R, C, D_prop,
D_vis), policy prior (pi), and value tower (V). It deliberately does not export
``build()``, so keeper/registry.py rejects ``model.name=blocks``.

Contents:
- ``blocks.py``: pre-norm ``MultiHeadAttention`` (fused SDPA + explicit weight
  readout, optional per-head QK-Norm), ``TransformerMLP``, ``TransformerBlock``,
  ``Transformer``, ``mark_cudagraph_step``, and ``make_2d_sincos``.
- ``norms.py``: idempotent, parameter-free knowledge-state normalizations
  (``K_NORMS``, ``SphericalNorm``, ``make_K_norm``) and norm-aware scale helpers
  (``K_coord_scale``, ``K_noise_sigma``, ``K_var_gamma``, ``K_dist_tau``).
- ``embeddings.py``: ``PatchPositionEmbedding``, ``VisualEmbedding``, and
  ``Vec2TokensEmbedding`` (bias-free projections + learned modality offsets).
"""

from .blocks import (
    MultiHeadAttention,
    Transformer,
    TransformerBlock,
    TransformerMLP,
    make_2d_sincos,
    mark_cudagraph_step,
)
from .embeddings import (
    PatchPositionEmbedding,
    Vec2TokensEmbedding,
    VisualEmbedding,
)
from .norms import (
    K_NORMS,
    K_coord_scale,
    K_dist_tau,
    K_noise_sigma,
    K_var_gamma,
    SphericalNorm,
    make_K_norm,
)

__all__ = [
    "K_NORMS",
    "K_coord_scale",
    "K_dist_tau",
    "K_noise_sigma",
    "K_var_gamma",
    "MultiHeadAttention",
    "PatchPositionEmbedding",
    "SphericalNorm",
    "Transformer",
    "TransformerBlock",
    "TransformerMLP",
    "Vec2TokensEmbedding",
    "VisualEmbedding",
    "make_2d_sincos",
    "make_K_norm",
    "mark_cudagraph_step",
]
