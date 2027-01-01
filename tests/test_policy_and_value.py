"""Offline CPU tests for Policy scaffolding, PolicyTrainModel, VLMValueHead, and ValueTrainModel.

Run offline on CPU::

    uv run pytest tests/test_policy_and_value.py
"""

from __future__ import annotations

import subprocess
import sys

import torch

from keeper.encoders import SmolVLM, SmolVLMConfig
from keeper.models.blocks import MultiHeadAttention, Transformer
from keeper.models.policies import Policy
from keeper.models.policies.mlp_policy import MLPPolicy, MLPPolicyConfig
from keeper.models.policy_train import PolicyTrainConfig, PolicyTrainModel
from keeper.models.value_train import ValueTrainConfig, ValueTrainModel
from keeper.models.value_train.model import apply_cross_task_negatives
from keeper.models.values import ValueHead
from keeper.models.values.vlm_value import VLMValueConfig, VLMValueHead, hl_gauss_expected, hl_gauss_targets
from keeper.models.world_model import WorldModel
from tests.conftest import FakeSmolVLMBackbone, FakeSmolVLMTokenizer
from tests.test_world_model import _fake_batch, _tiny_wm_cfg


# ----------------------------------------------------------- torch-free schemas


def test_all_new_schema_and_protocol_modules_stay_torch_free():
    """Every config/protocol module for policy, value, planning, rollouts, and envs imports zero torch."""
    code = (
        "import sys; "
        "import keeper.config.schema; "
        "keeper.config.schema.register_schemas(); "
        "import keeper.models.policies.base, keeper.models.policies.mlp_policy.config; "
        "import keeper.models.policy_train.config; "
        "import keeper.models.values.base, keeper.models.values.vlm_value.config; "
        "import keeper.models.value_train.config; "
        "import keeper.planning.config, keeper.envs.base, keeper.data.sources.rollouts.config; "
        "assert 'torch' not in sys.modules, 'torch was imported by schema/protocol modules'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


# ----------------------------------------------------------- blocks kv_mask


def test_attention_and_transformer_kv_mask_matches_explicit_and_ignores_padded_tokens():
    """kv_mask matches between fused SDPA and explicit softmax and prevents padded KV tokens from affecting outputs."""
    torch.manual_seed(0)
    attn = MultiHeadAttention(d_x_q=16, d_x_kv=16, dim=16, n_heads=4, qk_norm=True)
    tf = Transformer(dim=16, depth=2, n_heads=4, d_x_kv=16, hidden_ratio=2.0, dropout=0.0)
    x_q = torch.randn(2, 3, 16)
    x_kv_a = torch.randn(2, 5, 16)
    x_kv_b = x_kv_a.clone()
    x_kv_b[0, 3:] = 999.0                                         # corrupt padded positions for batch item 0
    x_kv_b[1, 4:] = -999.0                                        # corrupt padded position for batch item 1
    mask = torch.tensor([[True, True, True, False, False], [True, True, True, True, False]])

    out_sdpa_a, _ = attn(x_q, x_kv_a, return_attn=False, kv_mask=mask)
    out_sdpa_b, _ = attn(x_q, x_kv_b, return_attn=False, kv_mask=mask)
    out_exp_a, weights = attn(x_q, x_kv_a, return_attn=True, kv_mask=mask)
    assert torch.allclose(out_sdpa_a, out_sdpa_b, atol=1e-5)      # padded tokens ignored completely
    assert torch.allclose(out_sdpa_a, out_exp_a, atol=1e-5)       # SDPA matches explicit softmax
    assert weights is not None and (weights[0, :, :, 3:] == 0.0).all()

    tf_a = tf(x_q, x_kv_a, kv_mask=mask)
    tf_b = tf(x_q, x_kv_b, kv_mask=mask)
    assert torch.allclose(tf_a, tf_b, atol=1e-5)


# -------------------------------------------- Policy & PolicyTrainModel


def test_mlp_policy_contract_and_policy_train_model_bc_and_awr():
    """MLPPolicy satisfies Policy protocol; PolicyTrainModel caches G_llm, freezes WM/VLM, and supports BC + AWR."""
    torch.manual_seed(0)
    wm = WorldModel(_tiny_wm_cfg())
    vlm = SmolVLM(SmolVLMConfig(text_layers=[3], load_vision=False, load_text=True),
                  backbone=FakeSmolVLMBackbone(), tokenizer=FakeSmolVLMTokenizer())
    pol = MLPPolicy(MLPPolicyConfig(d_K=16, text_dim=16, n_taps=1, action_dim=4, frameskip=2, d_hidden=32))
    assert isinstance(pol, Policy)

    # Policy sample: noise_scale=0 is deterministic; explicit noise shifts output cleanly.
    K = torch.randn(2, 6, 16)
    G, G_mask = vlm.encode_text(["pick bowl", "open drawer"])
    a0 = pol.sample(K, G, G_mask, noise_scale=0.0)
    a1 = pol.sample(K, G, G_mask, noise_scale=0.0)
    assert a0.shape == (2, 2, 4) and torch.allclose(a0, a1)
    a_noisy = pol.sample(K, G, G_mask, noise=torch.ones_like(a0), noise_scale=1.0)
    assert torch.allclose(a_noisy - a0, torch.full_like(a0, pol.cfg.sample_std), atol=1e-6)

    # PolicyTrainModel Stage-2 BC: caches G_llm, freezes WM/encoder, saves ONLY policy.* keys.
    cfg = PolicyTrainConfig(window_len=6, frameskip=2, open_horizon=2, samples_per_window=2)
    runner = PolicyTrainModel(cfg, world_model=wm, encoder=vlm, policy=pol)
    runner.train(True)
    assert runner.world_model.training is False and runner.encoder.training is False
    assert all(k.startswith("policy.") for k in runner.trainable_state_dict())

    encode_calls = [0]
    orig_encode = vlm.encode_text

    def _counting_encode(texts):
        encode_calls[0] += 1
        return orig_encode(texts)

    vlm.encode_text = _counting_encode                            # type: ignore[method-assign]
    batch = _fake_batch(B=2, T=6)
    loss1, parts1 = runner.loss(batch)
    assert torch.isfinite(loss1) and "L_policy" in parts1
    loss1.backward()
    assert encode_calls[0] == 1
    # Second call with identical prompts hits in-memory text cache (0 new encode_text calls).
    loss2, _ = runner.loss(batch)
    assert torch.isfinite(loss2) and encode_calls[0] == 1

    # Stage-3b AWR mode with frozen ValueHead + filter_success_only.
    val_head = VLMValueHead(VLMValueConfig(d_K=16, text_dim=16, n_taps=1, d_V=16, n_q_V=4, depth=1, n_heads=4, n_bins=11))
    awr_cfg = PolicyTrainConfig(window_len=6, frameskip=2, open_horizon=2, awr_alpha=2.0, filter_success_only=True)
    awr_runner = PolicyTrainModel(awr_cfg, world_model=wm, encoder=vlm, value_head=val_head, policy=pol)
    awr_loss, awr_parts = awr_runner.loss(batch)
    assert torch.isfinite(awr_loss) and "awr_adv_mean" in awr_parts and "success_frac" in awr_parts


# -------------------------------------------- ValueHead & ValueTrainModel


def test_hl_gauss_targets_and_vlm_value_head_single_and_ensemble():
    """HL-Gauss targets integrate to 1 and recover y; VLMValueHead supports single tower, ensemble, and multi-tap H_vlm."""
    y = torch.tensor([0.05, 0.5, 0.95])
    probs = hl_gauss_targets(y, n_bins=51, sigma_ratio=0.75)
    assert probs.shape == (3, 51) and torch.allclose(probs.sum(dim=-1), torch.ones(3), atol=1e-5)
    edges = torch.linspace(0.0, 1.0, 52)
    centers = 0.5 * (edges[:-1] + edges[1:])
    recovered = (probs * centers).sum(dim=-1)
    assert torch.allclose(recovered, y, atol=0.02)
    assert torch.allclose(hl_gauss_expected(torch.log(probs.clamp(min=1e-8)), centers), recovered, atol=1e-4)

    # Single tower with 2 LLM taps and masked padding tokens (eval mode disables dropout for exact invariance).
    v_single = VLMValueHead(VLMValueConfig(d_K=16, text_dim=16, n_taps=2, d_V=16, n_q_V=4, depth=2, n_heads=4, n_bins=21)).eval()
    assert isinstance(v_single, ValueHead)
    K = torch.randn(2, 6, 16)
    H_a = torch.randn(2, 2, 10, 16)
    H_b = H_a.clone(); H_b[0, :, 7:] = 1e4
    H_mask = torch.ones(2, 10, dtype=torch.bool); H_mask[0, 7:] = False
    assert torch.allclose(v_single.score(K, H_a, H_mask), v_single.score(K, H_b, H_mask), atol=1e-5)

    # Multi-tower ensemble (M=3) scores mu_V - beta * sigma_V.
    v_ens = VLMValueHead(VLMValueConfig(
        d_K=16, text_dim=16, n_taps=2, d_V=16, n_q_V=4, depth=1, n_heads=4,
        n_bins=21, n_ensemble=3, ensemble_beta=1.5,
    )).eval()
    mean, std = v_ens.predict_distribution(K, H_a, H_mask)
    assert torch.allclose(v_ens.score(K, H_a, H_mask), mean - 1.5 * std, atol=1e-6)
    loss, parts = v_ens.loss(K, H_a, H_mask, torch.tensor([0.2, 0.8]))
    assert torch.isfinite(loss) and "v_ensemble_std" in parts


def test_cross_task_negatives_and_value_train_model_progress_dmc_td():
    """apply_cross_task_negatives swaps only distinct tasks; ValueTrainModel runs progress, dmc, and td with EMA."""
    prompts = ["pick bowl", "open drawer", "close stove"]
    tasks = ["t0", "t1", "t2"]
    targets = torch.tensor([0.8, 0.6, 0.9])
    new_p, new_t, is_neg = apply_cross_task_negatives(prompts, tasks, targets, p_neg=1.0)
    assert is_neg.all() and (new_t == 0.0).all()
    assert all(new_p[i] != prompts[i] for i in range(3))

    # Single-task batch produces zero false negatives.
    same_p, same_t, same_neg = apply_cross_task_negatives(["a", "a"], ["t0", "t0"], torch.tensor([0.5, 0.7]), p_neg=1.0)
    assert not same_neg.any() and same_p == ["a", "a"] and torch.equal(same_t, torch.tensor([0.5, 0.7]))

    wm = WorldModel(_tiny_wm_cfg())
    vlm = SmolVLM(SmolVLMConfig(text_layers=[3], load_vision=False, load_text=True),
                  backbone=FakeSmolVLMBackbone(), tokenizer=FakeSmolVLMTokenizer())
    batch = _fake_batch(B=2, T=6)

    for mode in ("progress", "dmc", "td"):
        val_head = VLMValueHead(VLMValueConfig(d_K=16, text_dim=16, n_taps=1, d_V=16, n_q_V=4, depth=1, n_heads=4, n_bins=11))
        vcfg = ValueTrainConfig(window_len=6, frameskip=2, open_horizon=2, target_mode=mode, p_neg=0.5, ema_tau=0.5)
        runner = ValueTrainModel(vcfg, world_model=wm, encoder=vlm, value=val_head)
        runner.train(True)
        assert all(k.startswith("value.") for k in runner.trainable_state_dict())
        loss, parts = runner.loss(batch)
        assert torch.isfinite(loss) and "L_value" in parts
        loss.backward()
        if mode == "td":
            assert runner.ema_value is not None
            before = next(runner.ema_value.parameters()).clone()
            for opt in runner.configure_optimizers():
                opt.step()
            runner.on_optimizer_step()
            after = next(runner.ema_value.parameters())
            assert not torch.allclose(before, after)              # EMA target tower updated
        else:
            assert runner.ema_value is None
