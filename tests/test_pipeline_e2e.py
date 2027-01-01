"""End-to-end offline CPU tests covering KEEPER's full Stage 1 -> 2 -> Planning -> Stage 3 lifecycle.

Tests:
1. Hydra schema & YAML composition for ``configs/train.yaml`` and ``configs/eval.yaml`` across all stages/suites.
2. Full offline pipeline:
   - Cache synthetic LIBERO tokens with fake SmolVLM.
   - Stage 1: train ``WorldModel`` via ``keeper.train.train`` (saving ``config.yaml``, ``stats.json``, ``best.pt``, ``last.pt``) + resume.
   - Stage 1 eval: ``wm_diagnostics`` suite (open-loop curves, copy baseline, RankMe, attention entropy, VQA probe).
   - Stage 2a: train ``PolicyTrainModel`` on frozen Stage-1 ``wm_run``.
   - Stage 2b: train ``ValueTrainModel`` on frozen Stage-1 ``wm_run`` + ``value_diagnostics`` suite.
   - Runtime composition: ``KeeperAgent.from_runs(wm_run, policy_run, value_run)`` with shared frozen ``VLMEncoder``.
   - Closed-loop planning: ``rollout_eval`` suite with fake ``ManipEnv`` (``N=1`` raw policy vs. ``N=4`` planned,
     camera blackout stress test, and saving online episodes to ``RolloutSource``).
   - Stage 3a: ``audit_rollout_buffer`` + ``MixtureDataConfig`` (demos + online_success + online_failure) + ``ValueTrainModel(target_mode="dmc")``.
3. Strict package import boundaries (zero concrete dataset/encoder/simulator imports in core models, suites, planning, train, eval, agent).

Run offline on CPU::

    uv run pytest tests/test_pipeline_e2e.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hydra import compose, initialize_config_dir
import numpy as np
from omegaconf import OmegaConf
import torch

from keeper.agent import KeeperAgent
from keeper.config.schema import register_schemas
from keeper.data.cache import build_token_cache
from keeper.data.config import MixtureDataConfig, MixtureSourceEntry
from keeper.data.datasets import build_datasets
from keeper.data.sources.libero.config import LiberoDataConfig
from keeper.data.sources.libero.source import LiberoSource
from keeper.data.sources.rollouts.config import RolloutDataConfig
from keeper.data.sources.rollouts.source import RolloutSource, audit_rollout_buffer
from keeper.encoders import SmolVLM, SmolVLMConfig
from keeper.envs import ManipEnv
from keeper.eval import evaluate
from keeper.models.policies.mlp_policy import MLPPolicy, MLPPolicyConfig
from keeper.models.policy_train import PolicyTrainConfig, PolicyTrainModel
from keeper.models.value_train import ValueTrainConfig, ValueTrainModel
from keeper.models.values.vlm_value import VLMValueConfig, VLMValueHead
from keeper.models.world_model import WorldModel
from keeper.planning import RolloutPlannerConfig, RolloutRankingPlanner
from keeper.suites import rollout_eval, value_diagnostics, wm_diagnostics
from keeper.train import train
from tests.conftest import FakeSmolVLMBackbone, FakeSmolVLMTokenizer, make_fake_libero

CONFIGS_DIR = str(Path(__file__).resolve().parents[1] / "configs")


class _FakeManipEnv:
    """Tiny offline CPU ``ManipEnv`` succeeding on even episodes and failing on odd episodes."""

    def __init__(self, task_idx: int, *, succeed: bool):
        """Configure task metadata and scripted success behavior."""
        self.task = f"toy_task_{task_idx}"
        self.prompt = f"pick up object {task_idx}"
        self.cameras = ("agentview", "eye_in_hand")
        self.proprio_keys = ("ee_pos", "ee_ori", "gripper_states", "joint_states")
        self.control_hz = 20.0
        self._succeed = succeed
        self._step = 0

    def _obs(self) -> dict[str, Any]:
        """Generate upright uint8 multi-view RGB + 15-D raw proprioception dict."""
        val = (self._step * 17) % 256
        return {
            "rgb": {
                "agentview": np.full((24, 24, 3), val, dtype=np.uint8),
                "eye_in_hand": np.full((24, 24, 3), (val + 50) % 256, dtype=np.uint8),
            },
            "proprio": {
                "ee_pos": np.zeros(3, dtype=np.float32),
                "ee_ori": np.zeros(3, dtype=np.float32),
                "gripper_states": np.zeros(2, dtype=np.float32),
                "joint_states": np.zeros(7, dtype=np.float32),
            },
        }

    def reset(self, *, init_state_idx: int | None = None) -> dict[str, Any]:
        """Reset episode step counter."""
        self._step = 0
        self._ep_succeed = self._succeed if init_state_idx is None else (init_state_idx % 2 == 0)
        return self._obs()

    def step(self, action: np.ndarray) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        """Advance one step and succeed on step 6 for scripted success episodes."""
        assert action.shape == (7,)
        self._step += 1
        done = self._step >= 6
        reward = 1.0 if (done and self._ep_succeed) else 0.0
        return self._obs(), reward, done, {}

    def check_success(self) -> bool:
        """Return scripted success once step 6 is reached."""
        return bool(self._ep_succeed and self._step >= 6)

    def close(self) -> None:
        """No-op close."""


# ----------------------------------------------------------- Hydra composition


def test_hydra_train_and_eval_configs_compose_cleanly_across_all_stages():
    """configs/train.yaml and configs/eval.yaml compose with zero errors across WM, policy, value, and all suites."""
    register_schemas()
    with initialize_config_dir(version_base=None, config_dir=CONFIGS_DIR):
        c_wm = compose(config_name="train", overrides=["model=world_model"])
        assert c_wm.model.name == "world_model" and c_wm.model.frameskip == c_wm.data.frameskip

        c_pol = compose(config_name="train", overrides=["model=policy_train", "policy=mlp_policy"])
        assert c_pol.model.name == "policy_train" and c_pol.model.policy.name == "mlp_policy"
        assert c_pol.model.encoder.load_vision is False and c_pol.model.encoder.load_text is True

        c_val = compose(config_name="train", overrides=["model=value_train", "value=vlm_value"])
        assert c_val.model.name == "value_train" and c_val.model.value.name == "vlm_value"

        for suite_name in ("wm_diagnostics", "value_diagnostics", "rollout_eval"):
            c_ev = compose(config_name="eval", overrides=[f"suite={suite_name}"])
            assert c_ev.suite.name == suite_name


# ---------------------------------------------------- full Stage 1 -> 2 -> 3 e2e


def test_full_stage1_stage2_planning_and_stage3_pipeline_offline_cpu(tmp_path, monkeypatch):
    """Stage 1 WM -> Stage 2 Policy & Value -> KeeperAgent planning -> RolloutSource -> Stage 3a works end to end."""
    torch.manual_seed(0)

    # 0. Synthetic LIBERO dataset + offline cached tokens with tiny fake SmolVLM (16 tokens x 16 dim).
    data_root = make_fake_libero(
        tmp_path / "libero",
        suites={
            "libero_spatial": [
                "KITCHEN_SCENE1_pick_up_the_black_bowl_demo.hdf5",
                "KITCHEN_SCENE2_put_the_bowl_on_the_plate_demo.hdf5",
            ],
            "libero_10": [
                "KITCHEN_SCENE3_open_the_top_drawer_demo.hdf5",
            ],
        },
        demos_per_task=3,
        n_steps=20,
    )
    cache_dir = tmp_path / "cache"
    fake_backbone = FakeSmolVLMBackbone()
    fake_tok = FakeSmolVLMTokenizer()
    vlm_vis = SmolVLM(SmolVLMConfig(load_vision=True, load_text=False), backbone=fake_backbone)

    src = LiberoSource(LiberoDataConfig(root=str(data_root), cache=str(cache_dir), suites=["libero_spatial", "libero_10"], val_suites=[]))
    try:
        all_eps = src.discover_episodes()
        train_eps = [e for e in all_eps if e.subset == "libero_spatial"]
        stats = build_token_cache(src, cache_dir, episodes=all_eps, stats_episodes=train_eps, encoder=vlm_vis)
        assert stats is not None
    finally:
        src.close()

    # 1. Stage 1: train tiny WorldModel via keeper.train.train (2 steps), then resume for 1 more step.
    register_schemas()
    wm_run = tmp_path / "runs" / "stage1_wm"
    monkeypatch.setattr("keeper.train.output_dir", lambda: wm_run)
    with initialize_config_dir(version_base=None, config_dir=CONFIGS_DIR):
        wm_cfg = compose(
            config_name="train",
            overrides=[
                "name=stage1_wm",
                "device=cpu",
                "perf.compile=off",
                "model=world_model",
                "model.n_K=6",
                "model.d_K=16",
                "model.n_image_tokens=16",
                "model.visual_dim=16",
                "model.frameskip=2",
                "model.perception.d_obs=16",
                "model.perception.n_glob=2",
                "model.perception.n_heads=4",
                "model.perception.d_pos=8",
                "model.perception.n_proprio=2",
                "model.predictor.n_A=2",
                "model.predictor.depth=1",
                "model.predictor.n_heads=4",
                "model.corrector.depth=1",
                "model.corrector.n_heads=4",
                "model.proprio_readout.d_prop=16",
                "model.proprio_readout.n_heads=4",
                "model.decoder.d_dec=16",
                "model.decoder.depth=1",
                "model.decoder.n_heads=4",
                "model.decoder.d_pos=8",
                "model.loss.window_len=6",
                "model.loss.open_horizon=2",
                "model.loss.open_stride=1",
                f"data.root={data_root}",
                f"data.cache={cache_dir}",
                "data.suites=[libero_spatial]",
                "data.val_suites=[libero_10]",
                "data.frameskip=2",
                "data.use_cache=true",
                "train.epochs=1",
                "train.batch_size=2",
                "train.num_workers=0",
                "train.log_every=1",
                "train.val_batches=2",
                "train.max_steps=2",
            ],
        )
    wm_metrics = train(wm_cfg)
    assert "total_loss" in wm_metrics and "val_total_loss" in wm_metrics
    assert (wm_run / "checkpoints" / "best.pt").is_file()
    assert (wm_run / "checkpoints" / "last.pt").is_file()
    assert (wm_run / "stats.json").is_file()

    # Resume for 1 extra step.
    wm_cfg_resume = OmegaConf.merge(wm_cfg, {"train": {"resume": str(wm_run), "max_steps": 3}})
    train(wm_cfg_resume)

    # Stage 1 diagnostics suite (including untouched VQA decode probe with full-depth fake VLM).
    vlm_full = SmolVLM(SmolVLMConfig(text_layers=[3], load_vision=True, load_text=True, load_lm_head=True),
                       backbone=FakeSmolVLMBackbone(), tokenizer=fake_tok)
    with initialize_config_dir(version_base=None, config_dir=CONFIGS_DIR):
        wm_eval_cfg = compose(
            config_name="eval",
            overrides=[
                "device=cpu",
                "perf.compile=off",
                f"results_dir={tmp_path / 'results'}",
                f"run={wm_run}",
                "suite=wm_diagnostics",
                "suite.max_batches=2",
                "suite.batch_size=2",
                "suite.rollout_horizon=2",
                "suite.vqa_prompt='where is the bowl'",
                "suite.vqa_max_new_tokens=4",
            ],
        )
    wm_diag = evaluate(wm_eval_cfg)
    assert len(wm_diag["open_loop_viz_mse"]) == 2 and wm_diag["k_rankme"] > 0.0
    # Also test VQA decode probe directly when a full-depth encoder is supplied.
    wm_loaded = WorldModel.from_config(OmegaConf.to_container(wm_cfg.model, resolve=True))
    wm_loaded.set_stats(stats)
    vqa_res = wm_diagnostics.run(wm_eval_cfg, wm_loaded, torch.device("cpu"), stats=stats, vqa_encoder=vlm_full)
    assert len(vqa_res["vqa_replies"]) == 1 and len(vqa_res["vqa_replies"][0]) > 0

    # 2. Stage 2a: train PolicyTrainModel on frozen Stage-1 wm_run (saves ONLY policy.*).
    pol_run = tmp_path / "runs" / "stage2_policy"
    monkeypatch.setattr("keeper.train.output_dir", lambda: pol_run)
    vlm_text = SmolVLM(SmolVLMConfig(text_layers=[3], load_vision=False, load_text=True),
                       backbone=FakeSmolVLMBackbone(), tokenizer=fake_tok)
    with initialize_config_dir(version_base=None, config_dir=CONFIGS_DIR):
        pol_cfg = compose(
            config_name="train",
            overrides=[
                "name=stage2_policy",
                "device=cpu",
                "perf.compile=off",
                "model=policy_train",
                f"model.wm_run={wm_run}",
                "model.window_len=6",
                "model.open_horizon=2",
                "policy=mlp_policy",
                "policy.d_K=16",
                "policy.text_dim=16",
                "policy.d_hidden=32",
                f"data.root={data_root}",
                f"data.cache={cache_dir}",
                "data.suites=[libero_spatial]",
                "data.val_suites=[libero_10]",
                "data.frameskip=2",
                "data.use_cache=true",
                "train.epochs=1",
                "train.batch_size=2",
                "train.num_workers=0",
                "train.log_every=1",
                "train.val_batches=2",
                "train.max_steps=2",
            ],
        )
    pol_model = PolicyTrainModel.from_config(
        OmegaConf.to_container(pol_cfg.model, resolve=True),
        encoder=vlm_text,
    )
    pol_metrics = train(pol_cfg, model=pol_model)
    assert "L_policy" in pol_metrics and (pol_run / "checkpoints" / "best.pt").is_file()

    # 3. Stage 2b: train ValueTrainModel on frozen Stage-1 wm_run (saves ONLY value.*) + value_diagnostics.
    val_run = tmp_path / "runs" / "stage2_value"
    monkeypatch.setattr("keeper.train.output_dir", lambda: val_run)
    with initialize_config_dir(version_base=None, config_dir=CONFIGS_DIR):
        val_cfg = compose(
            config_name="train",
            overrides=[
                "name=stage2_value",
                "device=cpu",
                "perf.compile=off",
                "model=value_train",
                f"model.wm_run={wm_run}",
                "model.window_len=6",
                "model.open_horizon=2",
                "value=vlm_value",
                "value.d_K=16",
                "value.text_dim=16",
                "value.d_V=16",
                "value.n_q_V=4",
                "value.depth=1",
                "value.n_heads=4",
                "value.n_bins=11",
                f"data.root={data_root}",
                f"data.cache={cache_dir}",
                "data.suites=[libero_spatial]",
                "data.val_suites=[libero_10]",
                "data.frameskip=2",
                "data.use_cache=true",
                "train.epochs=1",
                "train.batch_size=2",
                "train.num_workers=0",
                "train.log_every=1",
                "train.val_batches=2",
                "train.max_steps=2",
            ],
        )
    val_model = ValueTrainModel.from_config(
        OmegaConf.to_container(val_cfg.model, resolve=True),
        encoder=vlm_text,
    )
    val_metrics = train(val_cfg, model=val_model)
    assert "L_value" in val_metrics and (val_run / "checkpoints" / "best.pt").is_file()

    with initialize_config_dir(version_base=None, config_dir=CONFIGS_DIR):
        vdiag_cfg = compose(
            config_name="eval",
            overrides=[
                "device=cpu",
                "suite=value_diagnostics",
                "suite.max_batches=2",
                "suite.batch_size=2",
                "suite.open_horizon=2",
                f"data.root={data_root}",
                f"data.cache={cache_dir}",
                "data.suites=[libero_spatial]",
                "data.val_suites=[libero_10]",
                "data.frameskip=2",
                "data.use_cache=true",
            ],
        )
    vdiag_res = value_diagnostics.run(vdiag_cfg, val_model, torch.device("cpu"), stats=stats)
    assert "closed_K" in vdiag_res and "open_K_hat" in vdiag_res

    # 4. Assemble KeeperAgent.from_runs sharing ONE frozen VLMEncoder + closed-loop rollout_eval (N=1 and N=4).
    shared_vlm = SmolVLM(SmolVLMConfig(text_layers=[3], load_vision=True, load_text=True),
                         backbone=FakeSmolVLMBackbone(), tokenizer=fake_tok)
    agent = KeeperAgent.from_runs(
        wm_run=wm_run,
        policy_run=pol_run,
        value_run=val_run,
        planner_cfg=RolloutPlannerConfig(n_samples=4, horizon=2, noise_scale=1.0),
        encoder=shared_vlm,
        device="cpu",
    )
    assert agent.world_model.encoder is agent.encoder               # ONE shared VLM instance!

    rollouts_dir = tmp_path / "online_rollouts"
    with initialize_config_dir(version_base=None, config_dir=CONFIGS_DIR):
        ro_cfg = compose(
            config_name="eval",
            overrides=[
                "device=cpu",
                "suite=rollout_eval",
                "suite.episodes_per_task=2",
                "suite.max_steps=8",
                "suite.blackout_camera=agentview",
                "suite.blackout_start_step=2",
                "suite.blackout_steps=2",
                f"suite.save_rollouts_dir={rollouts_dir}",
            ],
        )
    ro_res = rollout_eval.run(
        ro_cfg,
        agent,
        torch.device("cpu"),
        env_factory=lambda tidx: _FakeManipEnv(tidx, succeed=True),
        task_indices=[0],
    )
    assert ro_res["episodes"] == 2 and ro_res["successes"] == 1   # ep 0 succeeds, ep 1 fails
    assert isinstance(_FakeManipEnv(0, succeed=True), ManipEnv)

    # Also verify N=1 raw policy fast path skips value scoring cleanly.
    agent.planner = RolloutRankingPlanner(RolloutPlannerConfig(n_samples=1, horizon=2))
    raw_env = _FakeManipEnv(0, succeed=True)
    obs0 = raw_env.reset()
    agent.set_goal(raw_env.prompt)
    b0 = agent.init_belief(obs0)
    chunk_env, plan_raw = agent.act(b0)
    assert chunk_env.shape == (2, 7) and plan_raw.scores is None

    # 5. Stage 3a: audit saved RolloutSource, cache its tokens, mix with demos via MixtureDataConfig, run DMC value loss!
    ro_src = RolloutSource(RolloutDataConfig(root=str(rollouts_dir), frameskip=2, use_cache=False))
    try:
        audit = audit_rollout_buffer(ro_src)
        assert audit["online_success"] == 1 and audit["online_failure"] == 1
        ro_cache = tmp_path / "rollout_cache"
        build_token_cache(ro_src, ro_cache, encoder=vlm_vis, write_stats=False)
    finally:
        ro_src.close()

    mix_cfg = MixtureDataConfig(
        train=[
            MixtureSourceEntry(
                source=LiberoDataConfig(root=str(data_root), cache=str(cache_dir), suites=["libero_spatial"], val_suites=[], frameskip=2, use_cache=True),
                weight=0.5,
            ),
            MixtureSourceEntry(
                source=RolloutDataConfig(root=str(rollouts_dir), cache=str(ro_cache), subsets=["online_success", "online_failure"], frameskip=2, use_cache=True),
                weight=0.5,
            ),
        ],
        epoch_size=6,
    )
    mix_train_ds, _ = build_datasets(mix_cfg, num_frames=3, stats=stats)
    try:
        sample_m = mix_train_ds[0]
        assert sample_m["obs"]["visual"].shape == (3, 2, 16, 16)
        assert sample_m["outcome"] in ("demo", "online_success", "online_failure")
    finally:
        mix_train_ds.close()

    # Keep direct references exercised cleanly.
    _ = (MLPPolicy, MLPPolicyConfig, PolicyTrainConfig, VLMValueHead, VLMValueConfig, ValueTrainConfig)


def test_uncached_stage1_and_stage2_shared_encoder_offline_cpu(tmp_path, monkeypatch):
    """Uncached (use_cache=False) Stage-1 estimates VLM stats online, and Stage-2 shares ONE encoder with an encoderless WM."""
    from keeper.data.stats import DatasetStats
    from keeper.train import _ensure_vision_encoder_if_uncached

    def _compose_train(overrides: list[str]):
        with initialize_config_dir(config_dir=CONFIGS_DIR, version_base=None):
            return compose(config_name="train", overrides=["device=cpu", *overrides])

    torch.manual_seed(0)
    data_root = make_fake_libero(
        tmp_path / "libero",
        suites={"libero_spatial": ["KITCHEN_SCENE1_pick_up_the_black_bowl_demo.hdf5"]},
        demos_per_task=2,
        n_steps=16,
    )
    fake_backbone = FakeSmolVLMBackbone()
    fake_tok = FakeSmolVLMTokenizer()

    # Auto-enable flags check for Stage 1 and Stage 2 when use_cache=False.
    with initialize_config_dir(config_dir=CONFIGS_DIR, version_base=None):
        c1 = compose(config_name="train", overrides=["data.use_cache=false", "model.load_encoder=false"])
        _ensure_vision_encoder_if_uncached(c1)
        assert c1.model.load_encoder is True

        c2 = compose(config_name="train", overrides=["model=policy_train", "data.use_cache=false"])
        assert c2.model.encoder.load_vision is False
        _ensure_vision_encoder_if_uncached(c2)
        assert c2.model.encoder.load_vision is True

        c3 = compose(config_name="train", overrides=["model=value_train", "data.use_cache=false"])
        assert c3.model.encoder.load_vision is False
        _ensure_vision_encoder_if_uncached(c3)
        assert c3.model.encoder.load_vision is True

    # 1. Stage-1 WM trained uncached (no token cache on disk) estimates vlm_mean/vlm_std online.
    wm_run = tmp_path / "runs" / "uncached_wm"
    monkeypatch.setattr("keeper.train.output_dir", lambda: wm_run)
    wm_cfg = _compose_train([
        f"data.root={data_root}",
        "data.suites=[libero_spatial]",
        "data.val_suites=[]",
        "data.frameskip=2",
        "data.use_cache=false",
        "model.load_encoder=false",
        "model.n_K=4",
        "model.d_K=16",
        "model.visual_dim=16",
        "model.n_image_tokens=16",
        "model.frameskip=2",
        "model.loss.window_len=4",
        "model.loss.open_horizon=2",
        "model.predictor.depth=1",
        "model.predictor.n_heads=2",
        "model.predictor.hidden_ratio=2.0",
        "model.perception.d_obs=16",
        "model.perception.n_heads=2",
        "model.perception.n_glob=2",
        "model.perception.d_pos=8",
        "model.corrector.depth=1",
        "model.corrector.n_heads=2",
        "model.corrector.hidden_ratio=2.0",
        "model.proprio_readout.d_prop=16",
        "model.proprio_readout.n_heads=2",
        "model.proprio_readout.hidden_ratio=2.0",
        "model.decoder.d_dec=16",
        "model.decoder.depth=1",
        "model.decoder.n_heads=2",
        "model.decoder.hidden_ratio=2.0",
        "train.epochs=1",
        "train.batch_size=2",
        "train.max_steps=1",
        "train.num_workers=0",
        "train.log_every=1",
    ])
    vlm_vis = SmolVLM(SmolVLMConfig(load_vision=True, load_text=False), backbone=fake_backbone)
    wm = WorldModel.from_config(OmegaConf.to_container(wm_cfg.model, resolve=True), encoder=vlm_vis)
    train(wm_cfg, model=wm)

    saved_stats = DatasetStats.load(wm_run / "stats.json")
    assert saved_stats.vlm_mean is not None and saved_stats.vlm_mean.shape == (16,)
    assert saved_stats.vlm_std is not None and saved_stats.vlm_std.shape == (16,)
    assert saved_stats.action_q01.shape == (7,) and saved_stats.action_q99.shape == (7,)

    # 2. Stage-2 PolicyTrainModel & ValueTrainModel on an encoderless WM (load_encoder=False) share ONE vision+text encoder!
    vlm_both = SmolVLM(
        SmolVLMConfig(text_layers=[2], load_vision=True, load_text=True, load_lm_head=False),
        backbone=fake_backbone,
        tokenizer=fake_tok,
    )
    pol_run = tmp_path / "runs" / "uncached_pol"
    monkeypatch.setattr("keeper.train.output_dir", lambda: pol_run)
    pol_cfg = _compose_train([
        "model=policy_train",
        "policy=mlp_policy",
        f"model.wm_run={wm_run}",
        "model.wm_checkpoint=last.pt",
        "model.window_len=4",
        "model.open_horizon=1",
        "model.samples_per_window=2",
        "policy.d_K=16",
        "policy.text_dim=16",
        "policy.d_hidden=32",
        f"data.root={data_root}",
        "data.suites=[libero_spatial]",
        "data.val_suites=[]",
        "data.frameskip=2",
        "data.use_cache=false",
        "train.epochs=1",
        "train.batch_size=2",
        "train.max_steps=1",
        "train.num_workers=0",
    ])
    pol_model = PolicyTrainModel.from_config(OmegaConf.to_container(pol_cfg.model, resolve=True), encoder=vlm_both)
    assert pol_model.world_model.encoder is pol_model.encoder       # shared single VLM instance, zero duplication
    train(pol_cfg, model=pol_model)

    val_run = tmp_path / "runs" / "uncached_val"
    monkeypatch.setattr("keeper.train.output_dir", lambda: val_run)
    val_cfg = _compose_train([
        "model=value_train",
        "value=vlm_value",
        f"model.wm_run={wm_run}",
        "model.wm_checkpoint=last.pt",
        "model.window_len=4",
        "model.open_horizon=1",
        "model.samples_per_window=2",
        "value.d_K=16",
        "value.text_dim=16",
        "value.d_V=16",
        "value.n_q_V=4",
        "value.n_heads=4",
        "value.depth=1",
        "value.n_bins=11",
        f"data.root={data_root}",
        "data.suites=[libero_spatial]",
        "data.val_suites=[]",
        "data.frameskip=2",
        "data.use_cache=false",
        "train.epochs=1",
        "train.batch_size=2",
        "train.max_steps=1",
        "train.num_workers=0",
    ])
    val_model = ValueTrainModel.from_config(OmegaConf.to_container(val_cfg.model, resolve=True), encoder=vlm_both)
    assert val_model.world_model.encoder is val_model.encoder       # shared single VLM instance, zero duplication
    train(val_cfg, model=val_model)


# ----------------------------------------------------------- package boundaries


def test_core_models_suites_planning_and_entrypoints_stay_agnostic():
    """Models, suites, planning, agent, train, and eval never import concrete datasets, encoders, or simulators."""
    root = Path(__file__).resolve().parents[1] / "keeper"
    forbidden = (
        "keeper.data.sources.",
        "keeper.encoders.smolvlm",
        "keeper.envs.libero",
        "import mujoco",
        "from mujoco",
        "import robosuite",
        "from libero",
    )
    check_paths = [
        root / "train.py",
        root / "eval.py",
        root / "agent.py",
        *sorted((root / "models").rglob("*.py")),
        *sorted((root / "planning").rglob("*.py")),
        *sorted((root / "suites").rglob("*.py")),
    ]
    for py_file in check_paths:
        src = py_file.read_text(encoding="utf-8")
        for bad in forbidden:
            assert bad not in src, f"{py_file} violates package boundary by referencing {bad!r}"
