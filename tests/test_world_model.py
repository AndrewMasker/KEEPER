"""Offline CPU tests for KEEPER's Stage-1 WorldModel (keeper/models/world_model/).

Verifies:
1. ``torch``-free config validation and strict ``from_config`` unknown-key rejection.
2. Zero-initialized residual + input-side ``slot_emb`` invariant (``norm(K + 0) = K``).
3. Learned deterministic ``K_init`` and zero weight decay on embeddings/norms/biases.
4. Multi-view missing-camera handling and ``correct(belief, None)`` sensor dropout.
5. ``DatasetStats`` standardization / ``decode_visual_raw`` round-trip and checkpoint persistence.
6. Symmetric Stage-1 loss terms, per-camera weights, and live vs. detached open-loop starts.
7. Frozen ``sample_beliefs()`` closed/open mix extraction for Stage-2/3 consumers.

Run offline on CPU::

    uv run pytest tests/test_world_model.py
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
from omegaconf.errors import ConfigKeyError
import pytest
import torch

from keeper.data.stats import DatasetStats
from keeper.encoders import SmolVLM, SmolVLMConfig
from keeper.models.world_model import Belief, WorldModel, WorldModelConfig
from keeper.runs import load_checkpoint, save_checkpoint
from tests.conftest import FakeSmolVLMBackbone, FakeSmolVLMTokenizer


def _tiny_wm_cfg(**overrides) -> WorldModelConfig:
    """Build a tiny fast CPU WorldModelConfig matching FakeSmolVLMBackbone (16 tokens x 16 dim)."""
    base = dict(
        load_encoder=False,
        n_K=6,
        d_K=16,
        K_norm="rmsnorm",
        init_belief_steps=2,
        num_cameras=2,
        n_image_tokens=16,
        visual_dim=16,
        proprio_dim=6,
        action_dim=4,
        frameskip=2,
        perception=dict(d_obs=16, n_glob=2, n_heads=4, d_pos=8, n_proprio=2),
        predictor=dict(n_A=2, depth=1, n_heads=4, hidden_ratio=2.0, dropout=0.0, noise_scale=0.0),
        corrector=dict(depth=1, n_heads=4, hidden_ratio=2.0, dropout=0.0, noise_scale=0.0),
        proprio_readout=dict(d_prop=16, depth=1, n_heads=4, hidden_ratio=2.0, dropout=0.0),
        decoder=dict(d_dec=16, depth=1, n_heads=4, d_pos=8, hidden_ratio=2.0, dropout=0.0),
        loss=dict(window_len=6, open_horizon=2, open_stride=1, detach_open_start=False),
    )
    base.update(overrides)
    return WorldModel.from_config(base).cfg


def _fake_batch(B: int = 2, T: int = 6, n_cam: int = 2, n_tok: int = 16, d_vis: int = 16,
                d_prop: int = 6, fs: int = 2, d_act: int = 4) -> dict:
    """Create a deterministic synthetic cached-token window batch."""
    torch.manual_seed(0)
    return {
        "obs": {
            "visual": torch.randn(B, T, n_cam, n_tok, d_vis) * 4.0 + 1.5,
            "proprio": torch.randn(B, T, d_prop),
        },
        "action": torch.randn(B, T, fs, d_act),
        "progress": torch.linspace(0.0, 1.0, T).unsqueeze(0).expand(B, T).clone(),
        "step_indices": torch.arange(T).unsqueeze(0).expand(B, T).clone() * fs,
        "episode_length": torch.full((B,), T * fs, dtype=torch.long),
        "success": torch.ones((B,), dtype=torch.float32),
        "outcome": ["demo"] * B,
        "prompt": [f"pick object {i}" for i in range(B)],
        "task": [f"task_{i}" for i in range(B)],
        "source": ["toy"] * B,
        "subset": ["sub"] * B,
        "episode": [f"ep_{i}" for i in range(B)],
    }


# ----------------------------------------------------------- config & schema


def test_world_model_config_stays_torch_free_and_rejects_unknown_keys():
    """keeper.models.world_model.config imports zero torch and from_config fails loudly on typos."""
    code = (
        "import sys; "
        "import keeper.models.world_model.config; "
        "assert 'torch' not in sys.modules, 'torch was imported by world_model.config'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

    with pytest.raises(ConfigKeyError):
        WorldModel.from_config({"n_K": 4, "bad_key": 123})
    with pytest.raises(ValueError, match="must be divisible"):
        WorldModel.from_config({"d_K": 15, "predictor": {"n_heads": 4}})


# ------------------------------------------------- slot_emb & filter invariants


def test_zero_init_residual_identity_with_input_side_slot_emb_and_learned_k_init():
    """At initialization, P and C act as exact identities on normalized K despite non-zero slot_emb."""
    torch.manual_seed(0)
    wm = WorldModel(_tiny_wm_cfg()).eval()
    assert wm.slot_emb.abs().max().item() > 0.0                   # slot_emb is non-zero

    K = wm.corrector.norm(torch.randn(2, wm.cfg.n_K, wm.cfg.d_K))
    a = torch.randn(2, wm.cfg.frameskip, wm.cfg.action_dim)
    obs = {
        "visual": torch.randn(2, wm.cfg.num_cameras, wm.cfg.n_image_tokens, wm.cfg.visual_dim),
        "proprio": torch.randn(2, wm.cfg.proprio_dim),
    }

    # P(K, a) == K and C(K, obs) == K strictly at init because slot_emb stays outside the residual skip.
    K_pred = wm.predict(Belief(K=K), a).K
    K_corr = wm.correct(Belief(K=K), obs).K
    assert torch.allclose(K_pred, K, atol=1e-6)
    assert torch.allclose(K_corr, K, atol=1e-6)

    # Learned K_init makes episode start completely deterministic across repeated calls.
    b1 = wm.init_belief(obs)
    b2 = wm.init_belief(obs)
    assert torch.allclose(b1.K, b2.K, atol=1e-7)

    # Missing cameras & full sensor dropout (obs=None) work cleanly.
    obs_one_cam = {"visual": obs["visual"][:, :1], "proprio": obs["proprio"]}
    b_one = wm.correct(b1, obs_one_cam, camera_indices=[0])
    assert b_one.K.shape == b1.K.shape
    assert wm.correct(b1, None) is b1


def test_weight_decay_excludes_k_init_slot_emb_cam_emb_biases_and_norms():
    """configure_optimizers places K_init, slot_emb, cam_emb, biases, and norms in the weight_decay=0 group."""
    wm = WorldModel(_tiny_wm_cfg())
    opts = wm.configure_optimizers()
    assert len(opts) == 1
    groups = opts[0].param_groups
    decay_ids = {id(p) for g in groups if g["weight_decay"] > 0 for p in g["params"]}
    no_decay_ids = {id(p) for g in groups if g["weight_decay"] == 0 for p in g["params"]}

    assert id(wm.K_init) in no_decay_ids
    assert id(wm.slot_emb) in no_decay_ids
    assert id(wm.corrector.perception_readout.cam_emb) in no_decay_ids
    assert id(wm.decoder.cam_emb) in no_decay_ids
    assert id(wm.predictor.out_proj.weight) in decay_ids
    assert id(wm.predictor.out_proj.bias) in no_decay_ids


# -------------------------------------------- stats, checkpoints, & Stage-1 loss


def test_stats_unstandardization_and_checkpoint_roundtrip_excluding_frozen_encoder(tmp_path):
    """vlm_mean/vlm_std round-trip D_vis to raw projector scale and persist in checkpoints without frozen encoder."""
    vlm = SmolVLM(SmolVLMConfig(load_vision=True, load_text=False), backbone=FakeSmolVLMBackbone())
    wm = WorldModel(_tiny_wm_cfg(), encoder=vlm)
    stats = DatasetStats(
        action_q01=-np.ones(4, dtype=np.float32),
        action_q99=np.ones(4, dtype=np.float32),
        proprio_mean={"p": np.zeros(6, dtype=np.float32)},
        proprio_std={"p": np.ones(6, dtype=np.float32)},
        vlm_mean=np.full(16, 2.5, dtype=np.float32),
        vlm_std=np.full(16, 5.0, dtype=np.float32),
    )
    wm.set_stats(stats)

    raw = torch.randn(2, 2, 16, 16) * 5.0 + 2.5
    assert torch.allclose(wm.unnormalize_visual(wm.normalize_visual(raw)), raw, atol=1e-5)

    # Frozen encoder keys are omitted from trainable_state_dict; vlm_mean/vlm_std buffers are kept.
    tstate = wm.trainable_state_dict()
    assert not any(k.startswith("encoder.") for k in tstate)
    assert "vlm_mean" in tstate and "vlm_std" in tstate

    ckpt = save_checkpoint(tmp_path, wm, wm.configure_optimizers(), epoch=1, step=3)
    wm_reloaded = WorldModel(_tiny_wm_cfg(), encoder=None)
    load_checkpoint(ckpt, wm_reloaded)
    assert torch.allclose(wm_reloaded.vlm_mean, wm.vlm_mean)
    assert torch.allclose(wm_reloaded.vlm_std, wm.vlm_std)

    # Raw RGB encoding works when an encoder is attached.
    rgb_obs = {"visual": torch.randint(0, 256, (1, 2, 2, 3, 24, 24), dtype=torch.uint8), "proprio": torch.randn(1, 2, 6)}
    enc = wm.encode_obs(rgb_obs)
    assert enc["visual"].shape == (1, 2, 2, 16, 16)


def test_stage1_loss_and_live_vs_detached_open_loop_start_gradients():
    """Symmetric Stage-1 loss produces finite grads; live open-loop starts send open-loop grads into C."""
    batch = _fake_batch()
    cfg = _tiny_wm_cfg(loss=dict(
        window_len=6, open_horizon=2, open_stride=1, detach_open_start=False,
        l_closed_corr_viz=0.5, l_closed_corr_prop=0.1, camera_weights=[1.0, 2.0],
    ))
    wm = WorldModel(cfg)
    loss, parts = wm.loss(batch)
    assert torch.isfinite(loss) and loss.dtype == torch.float32
    expected_keys = {
        "L_closed_dyn", "L_closed_rep", "L_open_match", "L_var",
        "L_init_corr_viz", "L_init_corr_prop",
        "L_closed_pred_viz", "L_closed_pred_prop",
        "L_closed_corr_viz", "L_closed_corr_prop",
        "L_open_pred_viz", "L_open_pred_prop",
        "d_dyn", "delta_K_norm",
    }
    assert expected_keys.issubset(parts.keys())
    loss.backward()
    assert wm.K_init.grad is not None and wm.slot_emb.grad is not None

    # Isolate open-loop loss only and verify detach_open_start=False vs True gradient into C.out_proj.
    open_only = dict(
        window_len=6, open_horizon=2, open_stride=1,
        l_closed_dyn=0.0, l_closed_rep=0.0, l_var=0.0,
        l_init_corr_viz=0.0, l_init_corr_prop=0.0,
        l_closed_pred_viz=0.0, l_closed_pred_prop=0.0,
        l_open_match=0.0, l_open_pred_viz=1.0, l_open_pred_prop=0.0,
    )
    wm_live = WorldModel(_tiny_wm_cfg(loss={**open_only, "detach_open_start": False}))
    wm_det = WorldModel(_tiny_wm_cfg(loss={**open_only, "detach_open_start": True}))
    # Break zero-init on predictor.out_proj so open-loop gradients flow cleanly through P into K_start.
    with torch.no_grad():
        wm_live.predictor.out_proj.weight.fill_(0.05)
        wm_det.load_state_dict(wm_live.state_dict())

    wm_live.loss(batch)[0].backward()
    wm_det.loss(batch)[0].backward()
    assert wm_live.corrector.out_proj.weight.grad is not None
    assert wm_live.corrector.out_proj.weight.grad.abs().max().item() > 0.0
    assert wm_det.corrector.out_proj.weight.grad is None or wm_det.corrector.out_proj.weight.grad.abs().max().item() == 0.0


def test_sample_beliefs_extracts_aligned_closed_and_open_transitions():
    """sample_beliefs returns aligned (K, K_next, action, progress, prompts) under no_grad."""
    wm = WorldModel(_tiny_wm_cfg())
    batch = _fake_batch(B=4, T=6)

    s_closed = wm.sample_beliefs(batch, open_horizon=2, open_fraction=0.0, samples_per_window=2)
    assert s_closed.K.shape == (8, wm.cfg.n_K, wm.cfg.d_K)
    assert s_closed.K_next.shape == s_closed.K.shape
    assert s_closed.action.shape == (8, wm.cfg.frameskip, wm.cfg.action_dim)
    assert not s_closed.is_open.any() and not s_closed.K.requires_grad

    s_open = wm.sample_beliefs(batch, open_horizon=2, open_fraction=1.0, samples_per_window=2)
    assert s_open.is_open.all() and len(s_open.prompts) == 8 and len(s_open.tasks) == 8
    assert s_open.K.shape == (8, wm.cfg.n_K, wm.cfg.d_K)

    # Also test with fake SmolVLM tokenizer available to ensure no side effects.
    _ = FakeSmolVLMTokenizer()
