# `keeper/models/blocks`

Shared neural building blocks used across **KEEPER**'s trainable transformer stacks (**P**, **R**, **C**, **D**\_prop, **D**\_vis, **π**, and **V**'s Value Tower). See [`docs/keeper_architecture.md`](../../../docs/keeper_architecture.md).

This package is a library, not a runnable model — it deliberately omits `build()`, so [`keeper/registry.py`](../../registry.py) rejects `model.name=blocks`.

## Contents

| File | What it holds |
| --- | --- |
| [blocks.py](blocks.py) | Pre-norm `MultiHeadAttention` (fused SDPA with optional `return_attn` explicit fallback and per-head QK-Norm), `TransformerMLP`, `TransformerBlock`, `Transformer` (with trailing LayerNorm), `mark_cudagraph_step`, and `make_2d_sincos` |
| [norms.py](norms.py) | `K_NORMS`, `SphericalNorm`, `make_K_norm`, and norm-invariant scale helpers (`K_coord_scale`, `K_noise_sigma`, `K_var_gamma`, `K_dist_tau`) |
| [embeddings.py](embeddings.py) | `PatchPositionEmbedding` (fixed 2D sin-cos grid + learned modality offset), `VisualEmbedding`, and `Vec2TokensEmbedding` (bias-free linear projections + per-token `mod_emb`) |
| [`__init__.py`](__init__.py) | Public library exports for `keeper.models.blocks` (no `build`) |
