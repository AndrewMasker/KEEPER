"""Offline CPU tests for the frozen SmolVLM wrapper (keeper/encoders/smolvlm.py).

Uses lightweight fake backbone and tokenizer fixtures from tests/conftest.py
so zero HuggingFace downloads occur.

Run offline on CPU::

    uv run pytest tests/test_smolvlm.py
"""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from keeper.encoders import SmolVLM, preprocess_smolvlm_images
from keeper.encoders.smolvlm import main as smolvlm_cli_main
from tests.conftest import FakeSmolVLMBackbone, FakeSmolVLMTokenizer


# ----------------------------------------------------------- image pipeline


def test_preprocess_smolvlm_images_matches_uint8_and_float_and_preserves_leading_dims():
    """uint8 [0, 255] and float [0, 1] produce identical [-1, 1] resized tensors for 4D and 5D inputs."""
    torch.manual_seed(0)
    img_u8 = torch.randint(0, 256, (2, 2, 3, 20, 28), dtype=torch.uint8)  # (B=2, n_cam=2, 3, H=20, W=28)
    img_f = img_u8.float() / 255.0

    out_u8 = preprocess_smolvlm_images(img_u8, image_size=32)
    out_f = preprocess_smolvlm_images(img_f, image_size=32)
    assert out_u8.shape == (2, 2, 3, 32, 32)
    assert out_u8.dtype == torch.float32
    assert out_u8.min().item() >= -1.0 - 1e-6 and out_u8.max().item() <= 1.0 + 1e-6
    assert torch.allclose(out_u8, out_f, atol=1e-6)

    # Exact endpoints: 0 -> -1.0, 255 -> +1.0 (mean=0.5, std=0.5).
    black = torch.zeros(1, 3, 32, 32, dtype=torch.uint8)
    white = torch.full((1, 3, 32, 32), 255, dtype=torch.uint8)
    assert torch.allclose(preprocess_smolvlm_images(black, image_size=32), torch.full((1, 3, 32, 32), -1.0))
    assert torch.allclose(preprocess_smolvlm_images(white, image_size=32), torch.ones(1, 3, 32, 32))


def test_preprocess_smolvlm_images_rejects_invalid_inputs():
    """Wrong rank, channel count, dtype, or image_size fail loudly with ValueError."""
    with pytest.raises(ValueError, match="expected images"):
        preprocess_smolvlm_images(torch.zeros(3, 16, 16, dtype=torch.uint8), image_size=32)
    with pytest.raises(ValueError, match="3 RGB channels"):
        preprocess_smolvlm_images(torch.zeros(1, 4, 16, 16, dtype=torch.uint8), image_size=32)
    with pytest.raises(ValueError, match="uint8"):
        preprocess_smolvlm_images(torch.zeros(1, 3, 16, 16, dtype=torch.int64), image_size=32)
    with pytest.raises(ValueError, match="image_size"):
        preprocess_smolvlm_images(torch.zeros(1, 3, 16, 16, dtype=torch.uint8), image_size=0)


# --------------------------------------------------- freezing & truncation


def test_smolvlm_stays_frozen_and_in_eval_mode(fake_smolvlm_parts):
    """Every SmolVLM parameter has requires_grad=False and parent .train(True) cannot toggle eval mode."""
    backbone, tok = fake_smolvlm_parts
    vlm = SmolVLM(n_text_layers=3, backbone=backbone, tokenizer=tok)

    assert all(not p.requires_grad for p in vlm.parameters())
    assert vlm.training is False
    vlm.train(True)                                                 # must be ignored
    assert vlm.training is False
    assert vlm.vision_model.training is False and vlm.text_model.training is False


def test_smolvlm_truncation_matches_exact_raw_intermediate_layer_without_final_norm():
    """Truncating to L_cut < full drops upper layers, skips final RMSNorm, and matches exact layer-L_cut states."""
    torch.manual_seed(0)
    full_backbone = FakeSmolVLMBackbone(num_hidden_layers=6)
    trunc_backbone = copy.deepcopy(full_backbone)
    tok = FakeSmolVLMTokenizer()

    vlm_full = SmolVLM(n_text_layers=None, backbone=full_backbone, tokenizer=tok)
    vlm_trunc = SmolVLM(n_text_layers=3, backbone=trunc_backbone, tokenizer=tok)

    assert vlm_full.n_text_layers == 6 and len(vlm_full.text_model.layers) == 6
    assert vlm_trunc.n_text_layers == 3 and len(vlm_trunc.text_model.layers) == 3
    assert isinstance(vlm_trunc.text_model.norm, nn.Identity)       # layer-6 RMSNorm skipped on layer-3 output
    assert not isinstance(vlm_full.text_model.norm, nn.Identity)    # full model keeps its final RMSNorm

    # Compute ground-truth raw layer-3 hidden states directly on full_backbone (no final norm).
    g_trunc, mask_trunc = vlm_trunc.encode_text(["pick up the black bowl", "open drawer"])
    enc = tok(["pick up the black bowl", "open drawer"], padding=True, add_special_tokens=True)
    with torch.no_grad():
        x = vlm_full.text_model.embed_tokens(enc["input_ids"])
        for layer in vlm_full.text_model.layers[:3]:
            x = layer(x, enc["attention_mask"])
    assert torch.allclose(g_trunc, x, atol=1e-6)
    assert mask_trunc.dtype == torch.bool and torch.equal(mask_trunc, enc["attention_mask"].bool())


# -------------------------------------------- vision, text, multimodal, VQA


def test_encode_images_handles_4d_5d_and_blackout_frames(fake_smolvlm_parts):
    """encode_images returns (..., n_image_tokens, hidden_dim) for 4D, 5D multi-view, and all-zero frames."""
    backbone, tok = fake_smolvlm_parts
    vlm = SmolVLM(n_text_layers=3, backbone=backbone, tokenizer=tok)
    assert (vlm.n_image_tokens, vlm.hidden_dim) == (16, 16)         # fake config: (32 / 4 / 2)^2 = 16 tokens

    single_cam = torch.randint(0, 256, (3, 3, 24, 24), dtype=torch.uint8)
    multi_cam = torch.randint(0, 256, (3, 2, 3, 24, 24), dtype=torch.uint8)
    blackout = torch.zeros(2, 3, 32, 32, dtype=torch.uint8)         # all-zero camera dropout must not be dropped

    t1 = vlm.encode_images(single_cam)
    t2 = vlm.encode_images(multi_cam)
    tb = vlm.encode_images(blackout)
    assert t1.shape == (3, 16, 16)
    assert t2.shape == (3, 2, 16, 16)
    assert tb.shape == (2, 16, 16) and torch.isfinite(tb).all()


def test_encode_text_handles_single_and_padded_batch(fake_smolvlm_parts):
    """encode_text returns (B, L_g, D) and right-padded boolean mask with pad positions marked False."""
    backbone, tok = fake_smolvlm_parts
    vlm = SmolVLM(n_text_layers=3, backbone=backbone, tokenizer=tok)

    g_single, m_single = vlm.encode_text("pick up the red bowl")
    assert g_single.shape == (1, 6, 16)                             # BOS + 5 words
    assert m_single.shape == (1, 6) and m_single.all()

    g_batch, m_batch = vlm.encode_text(["open drawer", "pick up the red bowl now"])
    assert g_batch.shape == (2, 7, 16)                              # padded to longest prompt (BOS + 6 words)
    assert m_batch[0].tolist() == [True, True, True, False, False, False, False]
    assert m_batch[1].all()


def test_encode_multimodal_splices_tokens_and_influences_causal_text_states(fake_smolvlm_parts):
    """encode_multimodal splices 3D/4D visual tokens before text so visual changes flow into text hidden states."""
    backbone, tok = fake_smolvlm_parts
    vlm = SmolVLM(n_text_layers=3, backbone=backbone, tokenizer=tok)

    torch.manual_seed(1)
    vis_a = torch.randn(2, 2, 16, 16)                               # (B=2, n_cam=2, n_tok=16, D=16)
    vis_b = torch.randn(2, 2, 16, 16)                               # distinct visual state, same prompt
    h_a, mask_a = vlm.encode_multimodal(vis_a, "put the bowl on the plate")
    h_b, mask_b = vlm.encode_multimodal(vis_b, "put the bowl on the plate")

    assert h_a.shape[0] == 2 and h_a.shape[2] == 16
    assert torch.equal(mask_a, mask_b) and mask_a.all()
    # Last token is "Assistant:" after the goal text; under causal attention it must see the visual change.
    assert not torch.allclose(h_a[:, -1], h_b[:, -1])

    # 3D single-camera shorthand (B, n_tok, D) works identically to (B, 1, n_tok, D).
    h_3d, _ = vlm.encode_multimodal(vis_a[:, 0], "put the bowl on the plate")
    h_4d, _ = vlm.encode_multimodal(vis_a[:, :1], "put the bowl on the plate")
    assert torch.allclose(h_3d, h_4d, atol=1e-6)

    # Bad token counts, widths, or mismatched batch prompt counts fail loudly.
    with pytest.raises(ValueError, match="visual tokens per camera"):
        vlm.encode_multimodal(torch.randn(2, 2, 8, 16), "prompt")
    with pytest.raises(ValueError, match="visual token dim"):
        vlm.encode_multimodal(torch.randn(2, 2, 16, 12), "prompt")
    with pytest.raises(ValueError, match="expected 2 text prompts"):
        vlm.encode_multimodal(vis_a, ["a", "b", "c"])


def test_generate_from_tokens_decodes_replies_from_full_model(fake_smolvlm_parts):
    """generate_from_tokens decodes assistant replies for single and variable-length batched prompts."""
    backbone, tok = fake_smolvlm_parts
    vlm = SmolVLM(n_text_layers=None, load_lm_head=True, backbone=backbone, tokenizer=tok)

    vis = torch.randn(2, 2, 16, 16)
    replies = vlm.generate_from_tokens(vis, ["where is the gripper", "is the red bowl on the plate"], max_new_tokens=4)
    assert len(replies) == 2 and all(isinstance(r, str) and len(r) > 0 for r in replies)


# -------------------------------------------- pruning, validation, and CLI


def test_stage_pruning_and_constructor_validation():
    """Disabling vision or text frees those submodules and fails loudly if called; bad init args raise ValueError."""
    tok = FakeSmolVLMTokenizer()

    vis_only = SmolVLM(load_vision=True, load_text=False, backbone=FakeSmolVLMBackbone())
    assert vis_only.text_model is None and vis_only.n_text_layers == 0
    assert vis_only.encode_images(torch.zeros(1, 3, 32, 32, dtype=torch.uint8)).shape == (1, 16, 16)
    with pytest.raises(RuntimeError, match="text_model is not loaded"):
        vis_only.encode_text("hello")

    text_only = SmolVLM(n_text_layers=3, load_vision=False, load_text=True, backbone=FakeSmolVLMBackbone(), tokenizer=tok)
    assert text_only.vision_model is None and text_only.connector is None
    with pytest.raises(RuntimeError, match="vision_model is not loaded"):
        text_only.encode_images(torch.zeros(1, 3, 32, 32, dtype=torch.uint8))
    with pytest.raises(RuntimeError, match="lm_model is not loaded"):
        text_only.generate_from_tokens(torch.randn(1, 16, 16), "hello")

    with pytest.raises(ValueError, match="at least one"):
        SmolVLM(load_vision=False, load_text=False, backbone=FakeSmolVLMBackbone())
    with pytest.raises(ValueError, match="load_lm_head=True requires all text layers"):
        SmolVLM(n_text_layers=3, load_lm_head=True, backbone=FakeSmolVLMBackbone(), tokenizer=tok)
    with pytest.raises(ValueError, match="exceeds backbone depth"):
        SmolVLM(n_text_layers=99, backbone=FakeSmolVLMBackbone(), tokenizer=tok)
    with pytest.raises(ValueError, match="tokenizer must be provided"):
        SmolVLM(n_text_layers=3, backbone=FakeSmolVLMBackbone(), tokenizer=None)


def test_smolvlm_cli_smoke_runs_end_to_end_on_local_png(tmp_path, monkeypatch, capsys):
    """CLI smoke script loads local PNGs, encodes images/text/multimodal states, and prints a reply."""
    img_path = tmp_path / "sample.png"
    Image.fromarray(np.full((24, 32, 3), 128, dtype=np.uint8)).save(img_path)

    # Patch SmolVLM constructor inside smolvlm.py so the CLI test uses the fake backbone offline.
    real_cls = SmolVLM
    monkeypatch.setattr(
        "keeper.encoders.smolvlm.SmolVLM",
        lambda **kw: real_cls(
            n_text_layers=kw.get("n_text_layers"),
            load_vision=kw.get("load_vision", True),
            load_text=kw.get("load_text", True),
            load_lm_head=kw.get("load_lm_head", False),
            backbone=FakeSmolVLMBackbone(),
            tokenizer=FakeSmolVLMTokenizer(),
        ),
    )

    smolvlm_cli_main(["--image", str(img_path), "--prompt", "where is the gripper", "--max-new-tokens", "4", "--device", "cpu"])
    out = capsys.readouterr().out
    assert "encode_images     : shape=(1, 1, 16, 16)" in out
    assert "encode_text       : shape=(1," in out
    assert "encode_multimodal : shape=(1," in out
    assert "reply             :" in out
