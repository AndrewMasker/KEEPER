"""Unit tests for shared transformer, normalization, and embedding blocks (keeper/models/blocks).

Run offline on CPU::

    uv run pytest tests/test_blocks.py
"""

from __future__ import annotations

import math

import pytest
import torch

from keeper.models.blocks import (
    K_NORMS,
    K_coord_scale,
    K_dist_tau,
    K_noise_sigma,
    K_var_gamma,
    MultiHeadAttention,
    PatchPositionEmbedding,
    SphericalNorm,
    Transformer,
    TransformerBlock,
    TransformerMLP,
    Vec2TokensEmbedding,
    VisualEmbedding,
    make_2d_sincos,
    make_K_norm,
    mark_cudagraph_step,
)


# -------------------------------------------------------------------- norms


@pytest.mark.parametrize("name", K_NORMS)
def test_k_norms_are_idempotent_and_have_expected_scale(name):
    """Every K norm is idempotent, parameter-free, and lands on its documented token norm."""
    torch.manual_seed(0)
    d_K = 16
    norm = make_K_norm(name=name, d_K=d_K)
    assert sum(p.numel() for p in norm.parameters()) == 0          # parameter-free: no learned affine gain or bias

    x = torch.randn(2, 5, d_K) * 3.0 + 1.5                         # arbitrary offset and scale
    y = norm(x)
    assert torch.allclose(norm(y), y, atol=1e-5)                   # idempotent: applying a second time is a no-op

    token_norms = y.norm(dim=-1)
    if name == "layernorm":
        assert torch.allclose(y.mean(dim=-1), torch.zeros_like(token_norms), atol=1e-5)
        assert torch.allclose(token_norms, torch.full_like(token_norms, math.sqrt(d_K)), atol=1e-4)
    elif name == "rmsnorm":
        assert torch.allclose(token_norms, torch.full_like(token_norms, math.sqrt(d_K)), atol=1e-4)
    elif name == "sphericalnorm":
        assert torch.allclose(token_norms, torch.ones_like(token_norms), atol=1e-5)


def test_spherical_norm_keeps_zero_vectors_finite():
    """SphericalNorm guards against division by zero on all-zero tokens."""
    norm = SphericalNorm()
    zeros = torch.zeros(2, 4, 8)
    out = norm(zeros)
    assert torch.isfinite(out).all() and torch.allclose(out, zeros)


def test_make_k_norm_rejects_unknown_name():
    """Unknown norm names fail loudly with ValueError."""
    with pytest.raises(ValueError, match="norm must be one of"):
        make_K_norm(name="batchnorm", d_K=16)


def test_k_noise_sigma_scales_with_norm_and_validates():
    """K_noise_sigma scales by 1/sqrt(d_K) for sphericalnorm so angular perturbation matches rmsnorm."""
    d_K = 16
    assert K_noise_sigma(0.1, "rmsnorm", d_K) == pytest.approx(0.1)
    assert K_noise_sigma(0.1, "layernorm", d_K) == pytest.approx(0.1)
    assert K_noise_sigma(0.1, "sphericalnorm", d_K) == pytest.approx(0.1 / math.sqrt(d_K))
    for name in K_NORMS:
        assert K_noise_sigma(0.0, name, d_K) == 0.0

    # Same noise_scale + same eps gives the exact same angular perturbation on rmsnorm and sphericalnorm.
    torch.manual_seed(0)
    raw = torch.randn(2, 5, d_K)
    eps = torch.randn_like(raw)
    k_rms = make_K_norm("rmsnorm", d_K)(raw)
    k_sph = make_K_norm("sphericalnorm", d_K)(raw)
    out_rms = make_K_norm("rmsnorm", d_K)(k_rms + K_noise_sigma(0.1, "rmsnorm", d_K) * eps)
    out_sph = make_K_norm("sphericalnorm", d_K)(k_sph + K_noise_sigma(0.1, "sphericalnorm", d_K) * eps)
    assert torch.allclose(out_sph, out_rms / math.sqrt(d_K), atol=1e-5)

    with pytest.raises(ValueError, match="noise_scale"):
        K_noise_sigma(-0.01, "rmsnorm", d_K)
    with pytest.raises(ValueError, match="d_K"):
        K_noise_sigma(0.05, "rmsnorm", 0)
    with pytest.raises(ValueError, match="norm must be one of"):
        K_noise_sigma(0.05, "batchnorm", d_K)


def test_k_var_gamma_and_k_dist_tau_scale_with_norm():
    """gamma_var scales linearly and tau quadratically with K_coord_scale across norms."""
    d_K = 16
    assert K_coord_scale("rmsnorm", d_K) == 1.0
    assert K_coord_scale("layernorm", d_K) == 1.0
    assert K_coord_scale("sphericalnorm", d_K) == pytest.approx(1.0 / math.sqrt(d_K))
    assert K_var_gamma(0.5, "rmsnorm", d_K) == pytest.approx(0.5)
    assert K_var_gamma(0.5, "sphericalnorm", d_K) == pytest.approx(0.5 / math.sqrt(d_K))
    assert K_dist_tau(0.05, "rmsnorm", d_K) == pytest.approx(0.05)
    assert K_dist_tau(0.05, "sphericalnorm", d_K) == pytest.approx(0.05 / d_K)
    assert K_var_gamma(0.0, "sphericalnorm", d_K) == 0.0
    assert K_dist_tau(0.0, "sphericalnorm", d_K) == 0.0

    with pytest.raises(ValueError, match="gamma_var"):
        K_var_gamma(-0.01, "rmsnorm", d_K)
    with pytest.raises(ValueError, match="tau"):
        K_dist_tau(-0.01, "rmsnorm", d_K)


# ------------------------------------------------------- attention & blocks


@pytest.mark.parametrize("qk_norm", [True, False])
def test_multi_head_attention_sdpa_matches_explicit_weights(qk_norm):
    """Fused SDPA (return_attn=False) matches explicit attention (return_attn=True) for self- and cross-attention."""
    torch.manual_seed(0)
    mha_self = MultiHeadAttention(d_x_q=16, d_x_kv=16, dim=16, n_heads=4, qk_norm=qk_norm)
    x_q = torch.randn(2, 6, 16)
    out_sdpa, attn_none = mha_self(x_q, return_attn=False)
    out_exp, attn = mha_self(x_q, return_attn=True)
    assert attn_none is None
    assert out_sdpa.shape == (2, 6, 16) and attn.shape == (2, 4, 6, 6)
    assert torch.allclose(out_sdpa, out_exp, atol=1e-5)
    assert torch.allclose(attn.sum(dim=-1), torch.ones(2, 4, 6), atol=1e-5)

    # Cross-attention with distinct query and KV widths (e.g. K querying observation tokens).
    mha_cross = MultiHeadAttention(d_x_q=16, d_x_kv=24, dim=16, n_heads=4, qk_norm=qk_norm)
    x_kv = torch.randn(2, 10, 24)
    out_c_sdpa, _ = mha_cross(x_q, x_kv, return_attn=False)
    out_c_exp, attn_c = mha_cross(x_q, x_kv, return_attn=True)
    assert out_c_sdpa.shape == (2, 6, 16) and attn_c.shape == (2, 4, 6, 10)
    assert torch.allclose(out_c_sdpa, out_c_exp, atol=1e-5)
    assert torch.allclose(attn_c.sum(dim=-1), torch.ones(2, 4, 6), atol=1e-5)


def test_attention_and_transformer_validate_constructor_args():
    """Invalid head divisibility and non-positive depth fail loudly with ValueError."""
    with pytest.raises(ValueError, match="divisible"):
        MultiHeadAttention(d_x_q=16, d_x_kv=16, dim=15, n_heads=4)
    with pytest.raises(ValueError, match="depth"):
        Transformer(dim=16, depth=0, n_heads=4)


def test_transformer_supports_self_and_cross_attention():
    """Transformer and TransformerBlock preserve query shapes for both self- and cross-attention."""
    torch.manual_seed(0)
    mlp = TransformerMLP(dim=16, hidden_ratio=2.5, dropout=0.0)
    assert mlp.d_hidden == 40
    assert mlp(torch.randn(2, 5, 16)).shape == (2, 5, 16)

    block = TransformerBlock(dim=16, n_heads=4, d_x_kv=24)
    x_q = torch.randn(2, 6, 16)
    x_kv = torch.randn(2, 12, 24)
    assert block(x_q, x_kv).shape == (2, 6, 16)

    stack_self = Transformer(dim=16, depth=2, n_heads=4)
    stack_cross = Transformer(dim=16, depth=2, n_heads=4, d_x_kv=24)
    assert stack_self(x_q).shape == (2, 6, 16)
    assert stack_cross(x_q, x_kv).shape == (2, 6, 16)


def test_mark_cudagraph_step_fires_only_on_compiled_modules(monkeypatch):
    """mark_cudagraph_step calls cudagraph_mark_step_begin only when a module is compiled."""
    calls = 0

    def fake_mark():
        nonlocal calls
        calls += 1

    monkeypatch.setattr(torch.compiler, "cudagraph_mark_step_begin", fake_mark)
    mod = Transformer(dim=16, depth=1, n_heads=4)

    mark_cudagraph_step(mod)                                       # uncompiled: must be a no-op
    assert calls == 0

    monkeypatch.setattr(mod, "_compiled_call_impl", mod._call_impl)  # simulate in-place torch.compile()
    mark_cudagraph_step(mod)
    assert calls == 1


def test_make_2d_sincos_produces_unique_codes_for_smolvlm_8x8_grid():
    """make_2d_sincos produces (64, dim) distinct row-major position codes for SmolVLM's 8x8 grid."""
    pos = make_2d_sincos(8, 8, 16)
    assert pos.shape == (64, 16)
    # Pairwise distances between all distinct grid locations must be strictly positive.
    dists = torch.cdist(pos, pos)
    eye = torch.eye(64, dtype=torch.bool)
    assert (dists[~eye] > 1e-3).all()

    with pytest.raises(ValueError, match="divisible by 4"):
        make_2d_sincos(8, 8, 6)
    with pytest.raises(ValueError, match="divisible by 4"):
        make_2d_sincos(8, 8, 0)


# --------------------------------------------------------------- embeddings


def test_patch_position_and_visual_embeddings_match_smolvlm_shapes():
    """PatchPositionEmbedding and VisualEmbedding map SmolVLM-like (B, 64, 576) tokens to (B, 64, d_obs)."""
    pos_emb = PatchPositionEmbedding(d_out=32, n_patches=64, d_pos=16)
    assert pos_emb().shape == (1, 64, 32)
    assert "pos_2d" in dict(pos_emb.named_buffers())               # fixed sin-cos grid is a buffer, not a parameter
    assert "pos_2d" not in dict(pos_emb.named_parameters())

    vis_emb = VisualEmbedding(n_patches=64, d_obs=32, d_pos=16, d_viz=576)
    tokens = torch.randn(3, 64, 576)                               # 3 batch items, 64 SmolVLM tokens, d_vlm=576
    out = vis_emb(tokens)
    assert out.shape == (3, 64, 32)

    with pytest.raises(ValueError, match="square number"):
        PatchPositionEmbedding(d_out=32, n_patches=10, d_pos=16)
    with pytest.raises(ValueError, match="square number"):
        PatchPositionEmbedding(d_out=32, n_patches=0, d_pos=16)
    with pytest.raises(ValueError, match="3D visual input"):
        vis_emb(tokens[:, None])                                   # accidental time axis
    with pytest.raises(ValueError, match="expected 64 visual tokens"):
        vis_emb(torch.randn(3, 1, 576))                            # must not silently broadcast over 64 positions


def test_vec2tokens_embedding_splits_flat_vectors_and_validates():
    """Vec2TokensEmbedding splits a flat chunked action (B, 28) into (B, n_tokens, d_token) tokens."""
    emb = Vec2TokensEmbedding(d_token=32, n_tokens=4, d_vec=28)    # frameskip=4 x d_a=7 = 28
    out = emb(torch.randn(3, 28))
    assert out.shape == (3, 4, 32)

    # Zero input still emits distinct per-token mod_emb vectors.
    zero_out = emb(torch.zeros(1, 28))
    assert torch.allclose(zero_out, emb.mod_emb)

    with pytest.raises(ValueError, match="n_tokens"):
        Vec2TokensEmbedding(d_token=32, n_tokens=0, d_vec=28)
    with pytest.raises(ValueError, match="2D input"):
        emb(torch.randn(3, 1, 28))                                 # accidental time axis
