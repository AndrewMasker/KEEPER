"""Offline CPU tests for the frozen SmolVLM wrapper and SmolVLMConfig (keeper/encoders/).

Uses lightweight fake backbone and tokenizer fixtures from tests/conftest.py
so zero HuggingFace downloads occur.

Run offline on CPU::

    uv run pytest tests/test_smolvlm.py
"""

from __future__ import annotations

import copy
import subprocess
import sys

import numpy as np
import pytest
import torch
from omegaconf.errors import ConfigKeyError, ValidationError
from PIL import Image
from torch import nn

from keeper.encoders import BaseEncoderConfig, SmolVLM, SmolVLMConfig, VLMEncoder, preprocess_smolvlm_images
from keeper.encoders.smolvlm.model import main as smolvlm_cli_main
from keeper.runs import load_checkpoint, save_checkpoint
from tests.conftest import FakeSmolVLMBackbone, FakeSmolVLMTokenizer


# ----------------------------------------------------------- config & schema


def test_smolvlm_config_stays_torch_free_and_validates():
    """Encoder base/config/smolvlm.config never import torch, validate fields, and from_config rejects unknown keys."""
    code = (
        "import sys; "
        "import keeper.encoders.base; "
        "import keeper.encoders.config; "
        "import keeper.encoders.smolvlm.config; "
        "assert 'torch' not in sys.modules, 'torch was imported by encoder schema/base modules'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

    # Valid defaults and multi-layer configs construct cleanly.
    default_cfg = SmolVLMConfig()
    assert isinstance(default_cfg, BaseEncoderConfig)
    assert default_cfg.name == "smolvlm"
    assert default_cfg.text_layers == [15] and default_cfg.load_lm_head is False

    with pytest.raises(ValueError, match="SmolVLMConfig.name"):
        SmolVLMConfig(name="other")
    with pytest.raises(ValueError, match="encoder.name"):
        BaseEncoderConfig(name="", model_id="m", text_layers=[1])
    with pytest.raises(ValueError, match="model_id"):
        SmolVLMConfig(model_id="")
    with pytest.raises(ValueError, match="at least one"):
        SmolVLMConfig(load_vision=False, load_text=False)
    with pytest.raises(ValueError, match="load_lm_head=True requires load_text=True"):
        SmolVLMConfig(load_text=False, load_lm_head=True)
    with pytest.raises(ValueError, match="non-empty"):
        SmolVLMConfig(text_layers=[])
    with pytest.raises(ValueError, match="positive integers"):
        SmolVLMConfig(text_layers=[0, 2])
    with pytest.raises(ValueError, match="strictly increasing"):
        SmolVLMConfig(text_layers=[3, 3])
    with pytest.raises(ValueError, match="strictly increasing"):
        SmolVLMConfig(text_layers=[4, 2])

    # Unknown keys and bad types fail loudly in from_config.
    tok = FakeSmolVLMTokenizer()
    with pytest.raises(ConfigKeyError):
        SmolVLM.from_config({"text_layers": [3], "unknown_key": 1}, backbone=FakeSmolVLMBackbone(), tokenizer=tok)
    with pytest.raises(ValidationError):
        SmolVLM.from_config({"text_layers": "three"}, backbone=FakeSmolVLMBackbone(), tokenizer=tok)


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


# ------------------------------------ freezing, truncation, & multi-layer taps


def test_smolvlm_stays_frozen_and_in_eval_mode(fake_smolvlm_parts):
    """Every SmolVLM parameter has requires_grad=False, implements VLMEncoder, and stays in eval mode."""
    backbone, tok = fake_smolvlm_parts
    vlm = SmolVLM(SmolVLMConfig(text_layers=[3]), backbone=backbone, tokenizer=tok)

    assert isinstance(vlm, VLMEncoder)
    assert vlm.name == "smolvlm"
    assert vlm.visual_dim == vlm.hidden_dim and vlm.text_dim == vlm.hidden_dim
    assert all(not p.requires_grad for p in vlm.parameters())
    assert vlm.training is False
    vlm.train(True)                                                 # must be ignored
    assert vlm.training is False
    assert vlm.vision_model.training is False and vlm.text_model.training is False


def test_smolvlm_single_and_multilayer_taps_match_exact_intermediate_states():
    """Truncated single/multi-layer taps match exact raw layer outputs and stay identical when load_lm_head=True."""
    torch.manual_seed(0)
    ref_backbone = FakeSmolVLMBackbone(num_hidden_layers=6)
    trunc_single = SmolVLM(SmolVLMConfig(text_layers=[3], load_lm_head=False),
                           backbone=copy.deepcopy(ref_backbone), tokenizer=FakeSmolVLMTokenizer())
    trunc_multi = SmolVLM(SmolVLMConfig(text_layers=[2, 4], load_lm_head=False),
                          backbone=copy.deepcopy(ref_backbone), tokenizer=FakeSmolVLMTokenizer())
    full_probe = SmolVLM(SmolVLMConfig(text_layers=[2, 4], load_lm_head=True),
                         backbone=copy.deepcopy(ref_backbone), tokenizer=FakeSmolVLMTokenizer())
    full_with_last = SmolVLM(SmolVLMConfig(text_layers=[2, 6], load_lm_head=False),
                             backbone=copy.deepcopy(ref_backbone), tokenizer=FakeSmolVLMTokenizer())

    # Physical truncation happens only when load_lm_head=False and max(text_layers) < full depth.
    assert trunc_single.active_text_layers == 3 and len(trunc_single.text_model.layers) == 3
    assert isinstance(trunc_single.text_model.norm, nn.Identity)
    assert trunc_multi.active_text_layers == 4 and len(trunc_multi.text_model.layers) == 4
    assert isinstance(trunc_multi.text_model.norm, nn.Identity)
    assert full_probe.active_text_layers == 6 and len(full_probe.text_model.layers) == 6
    assert not isinstance(full_probe.text_model.norm, nn.Identity)
    assert full_with_last.active_text_layers == 6 and not isinstance(full_with_last.text_model.norm, nn.Identity)

    # Compute ground-truth layer-by-layer hidden states directly on ref_backbone.
    prompts = ["pick up the black bowl", "open drawer"]
    enc = FakeSmolVLMTokenizer()(prompts, padding=True, add_special_tokens=True)
    with torch.no_grad():
        raw_layers = {}
        x = ref_backbone.model.text_model.embed_tokens(enc["input_ids"])
        for layer_idx, layer in enumerate(ref_backbone.model.text_model.layers, start=1):
            x = layer(x, enc["attention_mask"])
            raw_layers[layer_idx] = x
        normed_last = ref_backbone.model.text_model.norm(x)

    g_single, mask = trunc_single.encode_text(prompts)
    assert g_single.shape == (2, 1, enc["input_ids"].shape[1], 16)
    assert torch.allclose(g_single[:, 0], raw_layers[3], atol=1e-6)
    assert mask.dtype == torch.bool and torch.equal(mask, enc["attention_mask"].bool())

    g_multi, _ = trunc_multi.encode_text(prompts)
    g_probe, _ = full_probe.encode_text(prompts)
    assert g_multi.shape == (2, 2, enc["input_ids"].shape[1], 16)
    assert torch.allclose(g_multi[:, 0], raw_layers[2], atol=1e-6)
    assert torch.allclose(g_multi[:, 1], raw_layers[4], atol=1e-6)
    # Truncated training instance and full-depth probe instance produce bit-for-bit identical taps.
    assert torch.allclose(g_multi, g_probe, atol=1e-6)

    # Tapping [2, 6] gives raw layer 2 AND RMSNorm'd final layer 6.
    g_last, _ = full_with_last.encode_text(prompts)
    assert torch.allclose(g_last[:, 0], raw_layers[2], atol=1e-6)
    assert torch.allclose(g_last[:, 1], normed_last, atol=1e-6)


def test_training_truncated_checkpoint_reloads_with_full_depth_probe(tmp_path):
    """Training a model with truncated SmolVLM never prevents reloading the checkpoint with full-depth VQA probes."""

    class _ToyParent(nn.Module):
        """Mimics a KEEPER Stage-1/2 model that holds frozen SmolVLM and excludes it from checkpoints."""

        def __init__(self, vlm: SmolVLM):
            super().__init__()
            self.vlm = vlm
            self.head = nn.Linear(vlm.hidden_dim, 4)

        def trainable_state_dict(self) -> dict[str, torch.Tensor]:
            return {k: v for k, v in self.state_dict().items() if not k.startswith("vlm.")}

    torch.manual_seed(0)
    shared_backbone = FakeSmolVLMBackbone(num_hidden_layers=6)
    vlm_train = SmolVLM(SmolVLMConfig(text_layers=[3], load_lm_head=False),
                        backbone=copy.deepcopy(shared_backbone), tokenizer=FakeSmolVLMTokenizer())
    parent_train = _ToyParent(vlm_train)
    opt = torch.optim.AdamW(parent_train.head.parameters(), lr=1e-2)
    ckpt = save_checkpoint(tmp_path, parent_train, [opt], epoch=1, step=5)

    # Reload the exact same checkpoint with full depth + lm_head + different multi-layer taps.
    vlm_probe = SmolVLM(SmolVLMConfig(text_layers=[2, 4, 6], load_lm_head=True),
                        backbone=copy.deepcopy(shared_backbone), tokenizer=FakeSmolVLMTokenizer())
    parent_probe = _ToyParent(vlm_probe)
    state = load_checkpoint(ckpt, parent_probe)
    assert state.step == 5
    assert torch.allclose(parent_probe.head.weight, parent_train.head.weight)

    vis = torch.randn(1, 2, 16, 16)
    h_probe, _ = parent_probe.vlm.encode_multimodal(vis, "where is the bowl")
    assert h_probe.shape[1] == 3                                    # 3 tapped layers [2, 4, 6]
    replies = parent_probe.vlm.generate_from_tokens(vis, "where is the bowl", max_new_tokens=4)
    assert len(replies) == 1 and len(replies[0]) > 0


# -------------------------------------------- vision, text, multimodal, VQA


def test_encode_images_handles_4d_5d_and_blackout_frames(fake_smolvlm_parts):
    """encode_images returns (..., n_image_tokens, hidden_dim) for 4D, 5D multi-view, and all-zero frames."""
    backbone, tok = fake_smolvlm_parts
    vlm = SmolVLM(SmolVLMConfig(text_layers=[3]), backbone=backbone, tokenizer=tok)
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
    """encode_text returns (B, n_taps, L_g, D) and right-padded boolean mask with pad positions marked False."""
    backbone, tok = fake_smolvlm_parts
    vlm = SmolVLM(SmolVLMConfig(text_layers=[2, 4]), backbone=backbone, tokenizer=tok)
    assert vlm.n_taps == 2

    g_single, m_single = vlm.encode_text("pick up the red bowl")
    assert g_single.shape == (1, 2, 6, 16)                          # (B=1, n_taps=2, L_g=6, D=16)
    assert m_single.shape == (1, 6) and m_single.all()

    g_batch, m_batch = vlm.encode_text(["open drawer", "pick up the red bowl now"])
    assert g_batch.shape == (2, 2, 7, 16)                           # padded to longest prompt (BOS + 6 words)
    assert m_batch[0].tolist() == [True, True, True, False, False, False, False]
    assert m_batch[1].all()


def test_encode_multimodal_splices_tokens_and_influences_causal_text_states(fake_smolvlm_parts):
    """encode_multimodal splices 3D/4D visual tokens before text so visual changes flow into text hidden states."""
    backbone, tok = fake_smolvlm_parts
    vlm = SmolVLM(SmolVLMConfig(text_layers=[2, 4]), backbone=backbone, tokenizer=tok)

    torch.manual_seed(1)
    vis_a = torch.randn(2, 2, 16, 16)                               # (B=2, n_cam=2, n_tok=16, D=16)
    vis_b = torch.randn(2, 2, 16, 16)                               # distinct visual state, same prompt
    h_a, mask_a = vlm.encode_multimodal(vis_a, "put the bowl on the plate")
    h_b, mask_b = vlm.encode_multimodal(vis_b, "put the bowl on the plate")

    assert h_a.shape[0] == 2 and h_a.shape[1] == 2 and h_a.shape[3] == 16
    assert torch.equal(mask_a, mask_b) and mask_a.all()
    # Last token is "Assistant:" after the goal text; under causal attention it must see the visual change at every tap.
    assert not torch.allclose(h_a[:, 0, -1], h_b[:, 0, -1])
    assert not torch.allclose(h_a[:, 1, -1], h_b[:, 1, -1])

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


def test_generate_from_tokens_works_alongside_midlayer_taps(fake_smolvlm_parts):
    """load_lm_head=True enables full-depth generation even when text_layers taps intermediate layers."""
    backbone, tok = fake_smolvlm_parts
    vlm = SmolVLM(SmolVLMConfig(text_layers=[3], load_lm_head=True), backbone=backbone, tokenizer=tok)

    vis = torch.randn(2, 2, 16, 16)
    h, _ = vlm.encode_multimodal(vis, ["where is the gripper", "is the red bowl on the plate"])
    assert h.shape[1] == 1                                          # still taps layer 3 only
    replies = vlm.generate_from_tokens(vis, ["where is the gripper", "is the red bowl on the plate"], max_new_tokens=4)
    assert len(replies) == 2 and all(isinstance(r, str) and len(r) > 0 for r in replies)


# -------------------------------------------- pruning, validation, and CLI


def test_stage_pruning_and_backbone_depth_validation():
    """Disabling vision or text frees those submodules and fails loudly if called; out-of-range taps fail loudly."""
    tok = FakeSmolVLMTokenizer()

    vis_only = SmolVLM(SmolVLMConfig(load_vision=True, load_text=False), backbone=FakeSmolVLMBackbone())
    assert vis_only.text_model is None and vis_only.text_layers == () and vis_only.active_text_layers == 0
    assert vis_only.encode_images(torch.zeros(1, 3, 32, 32, dtype=torch.uint8)).shape == (1, 16, 16)
    with pytest.raises(RuntimeError, match="text_model is not loaded"):
        vis_only.encode_text("hello")

    text_only = SmolVLM(SmolVLMConfig(text_layers=[3], load_vision=False, load_text=True),
                        backbone=FakeSmolVLMBackbone(), tokenizer=tok)
    assert text_only.vision_model is None and text_only.connector is None
    with pytest.raises(RuntimeError, match="vision_model is not loaded"):
        text_only.encode_images(torch.zeros(1, 3, 32, 32, dtype=torch.uint8))
    with pytest.raises(RuntimeError, match="lm_model is not loaded"):
        text_only.generate_from_tokens(torch.randn(1, 16, 16), "hello")

    with pytest.raises(ValueError, match="exceeds backbone depth"):
        SmolVLM(SmolVLMConfig(text_layers=[99]), backbone=FakeSmolVLMBackbone(), tokenizer=tok)
    with pytest.raises(ValueError, match="tokenizer must be provided"):
        SmolVLM(SmolVLMConfig(text_layers=[3]), backbone=FakeSmolVLMBackbone(), tokenizer=None)


def test_smolvlm_cli_smoke_runs_with_multilayer_taps_and_no_generate(tmp_path, monkeypatch, capsys):
    """CLI smoke script constructs SmolVLMConfig, supports multi-layer --text-layers, and handles --no-generate."""
    img_path = tmp_path / "sample.png"
    Image.fromarray(np.full((24, 32, 3), 128, dtype=np.uint8)).save(img_path)

    real_from_config = SmolVLM.from_config
    monkeypatch.setattr(
        SmolVLM,
        "from_config",
        classmethod(lambda cls, cfg: real_from_config(cfg, backbone=FakeSmolVLMBackbone(), tokenizer=FakeSmolVLMTokenizer())),
    )

    smolvlm_cli_main(["--image", str(img_path), "--prompt", "where is the gripper",
                      "--text-layers", "2", "4", "--max-new-tokens", "4", "--device", "cpu"])
    out = capsys.readouterr().out
    assert "encode_images     : shape=(1, 1, 16, 16)" in out
    assert "encode_text       : shape=(1, 2," in out and "taps=[2, 4] (active=6/6)" in out
    assert "encode_multimodal : shape=(1, 2," in out
    assert "reply             :" in out

    # --no-generate physically truncates to max(text_layers)=4 and omits reply.
    smolvlm_cli_main(["--image", str(img_path), "--prompt", "where is the gripper",
                      "--text-layers", "2", "4", "--no-generate", "--device", "cpu"])
    out2 = capsys.readouterr().out
    assert "taps=[2, 4] (active=4/6)" in out2
    assert "reply             :" not in out2
