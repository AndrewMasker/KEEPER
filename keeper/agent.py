"""High-level runtime composer for KEEPER: composes WM, Policy, ValueHead, Planner, and ONE shared VLMEncoder.

See docs/keeper_architecture.md (§1 "How the pieces pipe together at runtime"):

    Once per command:
      agent.set_goal(prompt)           -> cached (G_llm, G_mask)

    Every replan:
      plan = agent.act(belief)         -> N x H_plan closed-loop rollouts,
                                          single batched V pass,
                                          denormalized env action chunk (frameskip, action_dim)
      # execute chunk on robot / env, then:
      belief = agent.step_belief(belief, executed_chunk_env, next_obs)

``KeeperAgent`` owns zero training logic and keeps every component swappable:
you can assemble any compatible ``(wm_run, policy_run, value_run)`` via
``KeeperAgent.from_runs(...)`` (including ``value_run=None`` for raw N=1 policy
evaluation), sharing a single frozen ``VLMEncoder`` instance in VRAM across
live camera encoding, goal text encoding, and terminal value scoring.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import OmegaConf
import torch
from torch import nn

from keeper.data.base import concat_proprio
from keeper.data.stats import DatasetStats
from keeper.encoders.base import VLMEncoder
from keeper.models.policies.base import Policy
from keeper.models.policy_train.model import _freeze_module, _load_frozen_value_head, _load_frozen_world_model
from keeper.models.values.base import ValueHead
from keeper.models.world_model import Belief, WorldModel
from keeper.planning import PlanResult, RolloutPlannerConfig, RolloutRankingPlanner
from keeper.registry import build_encoder, build_policy
from keeper.runs import load_model_state


def _load_frozen_policy(run_dir: str | Path, checkpoint: str) -> Policy:
    """Load only the trainable ``Policy`` weights from a Stage-2/3b ``policy_train`` run and freeze it."""
    run_path = Path(run_dir)                                                  # accept a str or Path
    cfg = OmegaConf.load(run_path / "config.yaml")                            # load the resolved config the policy run trained with
    pol_cfg = OmegaConf.to_container(cfg.model.policy, resolve=True)          # resolve interpolations into plain dict for build_policy
    policy = build_policy(pol_cfg)                                            # instantiate the exact Policy plugin via registry
    payload = torch.load(run_path / "checkpoints" / checkpoint, map_location="cpu", weights_only=True)  # safe tensor-only load on CPU
    # Strip the "policy." prefix written by PolicyTrainModel.trainable_state_dict().
    stripped = {                                                              # map wrapper keys back to bare Policy parameter names
        (k.removeprefix("policy.") if k.startswith("policy.") else k): v
        for k, v in payload["model"].items()
    }
    load_model_state(policy, stripped)                                        # strictly verify and load Policy weights
    _freeze_module(policy)                                                    # disable grads and lock eval mode for inference
    return policy


class KeeperAgent:
    """Runtime manipulation controller composing ``(WorldModel, Policy, ValueHead, Planner, VLMEncoder, DatasetStats)``."""

    def __init__(
        self,
        *,
        world_model: WorldModel,
        policy: Policy | None,
        value_head: ValueHead | None,
        encoder: VLMEncoder | None,
        stats: DatasetStats | None,
        cameras: Sequence[str],
        proprio_keys: Sequence[str],
        planner: RolloutRankingPlanner | None = None,
        device: str | torch.device = "cpu",
    ):
        """Attach all runtime components, lock them in eval mode, and move them to ``device``."""
        # Store runtime device, canonical sensor key ordering, and train-only normalization stats.
        self.device = torch.device(device)                                    # normalize str or torch.device
        self.cameras = tuple(cameras)                                         # ordered camera names matching WorldModel camera slots
        self.proprio_keys = tuple(proprio_keys)                               # ordered proprio field names matching DatasetStats
        self.stats = stats                                                    # train-only stats for action and proprio boundary conversions

        # Freeze and place the single shared VLMEncoder, then wire it into WorldModel.
        self.encoder = encoder                                                # one frozen VLM shared across camera, text, and value passes
        if isinstance(self.encoder, nn.Module):                               # guard for lightweight non-nn.Module test fakes
            _freeze_module(self.encoder)                                      # disable grads and lock eval mode
            self.encoder.to(self.device)                                      # place VLM weights on runtime device

        self.world_model = world_model                                        # Stage-1 predict-correct filter + decoders
        # Share the single runtime VLMEncoder inside WorldModel so VRAM never holds two copies.
        if self.encoder is not None:                                          # wire shared VLM into WM for live RGB frame encoding
            self.world_model.encoder = self.encoder
        _freeze_module(self.world_model)                                      # disable grads and lock eval mode
        self.world_model.to(self.device)                                      # move WM weights and (vlm_mean, vlm_std) buffers to device

        # Freeze and place optional Policy and ValueHead modules, and attach the planner.
        self.policy = policy                                                  # optional Policy (None allowed for WM-only diagnostics)
        if isinstance(self.policy, nn.Module):                                # freeze and move Policy onto runtime device
            _freeze_module(self.policy)
            self.policy.to(self.device)

        self.value_head = value_head                                          # optional ValueHead (None => raw N=1 policy execution)
        if isinstance(self.value_head, nn.Module):                            # freeze and move ValueHead + bin_centers onto runtime device
            _freeze_module(self.value_head)
            self.value_head.to(self.device)

        self.planner = RolloutRankingPlanner() if planner is None else planner  # receding-horizon rollout-ranking MPC planner

        # Per-command cached text state populated by set_goal().
        self._prompt: str | None = None                                       # active natural-language instruction string
        self._G_llm: torch.Tensor | None = None                               # (1, n_taps, L_g, text_dim) cached goal hidden states
        self._G_mask: torch.Tensor | None = None                              # (1, L_g) bool cached goal token validity mask

    @classmethod
    def from_runs(
        cls,
        *,
        wm_run: str | Path,
        policy_run: str | Path | None = None,
        value_run: str | Path | None = None,
        wm_checkpoint: str = "best.pt",
        policy_checkpoint: str = "best.pt",
        value_checkpoint: str = "best.pt",
        planner_cfg: RolloutPlannerConfig | Mapping[str, Any] | None = None,
        encoder_cfg: Mapping[str, Any] | None = None,
        encoder: VLMEncoder | None = None,
        stats: DatasetStats | None = None,
        device: str | torch.device = "cpu",
    ) -> "KeeperAgent":
        """Assemble a ``KeeperAgent`` from independent WM, Policy, and optional Value run folders."""
        # Load the frozen Stage-1 WorldModel and its train-only normalization stats.
        wm_path = Path(wm_run)                                                # accept a str or Path
        wm_cfg = OmegaConf.load(wm_path / "config.yaml")                      # read WM run's resolved camera and proprio schema
        wm = _load_frozen_world_model(wm_path, wm_checkpoint)                 # restore WM without a duplicate VLM copy and freeze

        # Resolve stats from the WM run folder unless overridden.
        if stats is None and (wm_path / "stats.json").is_file():              # auto-load train-only stats saved alongside WM run
            stats = DatasetStats.load(wm_path / "stats.json")                 # action quantiles, proprio z-scores, and VLM scale stats
        if stats is not None:                                                 # sync VLM un-standardization buffers onto WM
            wm.set_stats(stats)                                               # ensures decode_visual_raw(K) restores raw projector scale

        # Read canonical camera/proprio ordering from WM config and load optional Policy and ValueHead.
        cameras = list(wm_cfg.data.cameras) if "cameras" in wm_cfg.data else [f"cam_{i}" for i in range(wm.cfg.num_cameras)]  # ordered cameras
        proprio_keys = list(wm_cfg.data.proprio_keys) if "proprio_keys" in wm_cfg.data else []  # ordered proprio field names

        policy = _load_frozen_policy(policy_run, policy_checkpoint) if policy_run is not None else None        # frozen Policy if provided
        value_head = _load_frozen_value_head(value_run, value_checkpoint) if value_run is not None else None   # frozen ValueHead if provided

        # Build ONE shared frozen VLMEncoder covering vision + text (unless caller injected one).
        if encoder is None:                                                   # assemble single VLM config from override or run configs
            if encoder_cfg is not None:                                       # explicit caller encoder config takes highest priority
                enc_dict = dict(encoder_cfg)                                  # shallow copy so we can set vision/text flags safely
            else:
                # Prefer policy/value run's encoder config (carries text_layers) if available, else WM's encoder.
                src_run = value_run or policy_run                             # value/policy configs specify the exact LLM text tap layers
                if src_run is not None:                                       # inherit full encoder spec from downstream run
                    src_cfg = OmegaConf.load(Path(src_run) / "config.yaml")   # load downstream run's resolved config
                    enc_dict = dict(OmegaConf.to_container(src_cfg.model.encoder, resolve=True))  # resolved encoder kwargs
                else:
                    enc_dict = {"name": wm.cfg.encoder_name}                  # WM-only mode: fall back to WM's recorded encoder name
                    if wm.cfg.encoder_model_id:                               # preserve custom HF/local model ID when recorded
                        enc_dict["model_id"] = wm.cfg.encoder_model_id
            enc_dict["load_vision"] = True                                    # live runtime always needs the vision tower for camera frames
            enc_dict["load_text"] = (policy is not None or value_head is not None)  # load LLM layers only if policy or value needs them
            enc_dict.setdefault("load_lm_head", False)                        # skip unused LM decoding head unless explicitly requested
            encoder = build_encoder(enc_dict)                                 # instantiate the single shared VLM backbone

        # Build the rollout-ranking planner and return the assembled frozen runtime agent.
        planner = (                                                           # resolve planner config or use defaults
            RolloutRankingPlanner.from_config(planner_cfg)
            if planner_cfg is not None else RolloutRankingPlanner()
        )
        return cls(
            world_model=wm,
            policy=policy,
            value_head=value_head,
            encoder=encoder,
            stats=stats,
            cameras=cameras,
            proprio_keys=proprio_keys,
            planner=planner,
            device=device,
        )

    # ---------------------------------------------- 4-step runtime control loop

    @torch.no_grad()
    def set_goal(self, prompt: str) -> None:
        """Encode and cache ``G_llm`` once per natural-language command."""
        if self.encoder is None:                                              # encoding natural language requires a loaded VLM
            raise RuntimeError("KeeperAgent.set_goal requires a loaded VLMEncoder")
        self._prompt = prompt                                                 # keep raw string for batched terminal value scoring
        self._G_llm, self._G_mask = self.encoder.encode_text(prompt)          # (1, n_taps, L_g, text_dim), (1, L_g) bool cached for episode

    def _prepare_obs(
        self,
        raw_obs: Mapping[str, Any],
        *,
        camera_indices: Sequence[int] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Convert raw env observation dict ``{rgb, proprio}`` into device tensors matching ``WorldModel``."""
        # Convert raw RGB frames (named dict, tensor, or ndarray) into a batched NCHW visual tensor.
        rgb = raw_obs["rgb"]                                                  # live camera images (or pre-encoded visual tokens)
        if isinstance(rgb, Mapping):                                          # {cam_name: (H, W, 3) uint8} named camera dict
            cam_names = self.cameras if camera_indices is None else [self.cameras[i] for i in camera_indices]  # ordered active cameras
            rgb_arr = np.stack([np.asarray(rgb[c], dtype=np.uint8) for c in cam_names], axis=0)  # (n_cam, H, W, 3) uint8 stacked
            vis = torch.from_numpy(np.ascontiguousarray(np.transpose(rgb_arr, (0, 3, 1, 2)))).unsqueeze(0)  # (1, n_cam, 3, H, W) NCHW
        elif torch.is_tensor(rgb):                                            # caller already provided a PyTorch tensor
            vis = rgb if rgb.ndim in (4, 5) else rgb.unsqueeze(0)             # ensure leading batch dim B=1
        else:
            arr = np.asarray(rgb)                                             # coerce array-like RGB or token input
            if arr.ndim == 4 and arr.shape[-1] == 3:                          # (n_cam, H, W, 3) NHWC -> (1, n_cam, 3, H, W) NCHW
                vis = torch.from_numpy(np.ascontiguousarray(np.transpose(arr, (0, 3, 1, 2)))).unsqueeze(0)
            else:
                vis = torch.from_numpy(arr)                                   # already channel-first or pre-encoded visual tokens
                if vis.ndim == 3:                                             # unbatched (n_cam, P, visual_dim) tokens
                    vis = vis.unsqueeze(0)                                    # (1, n_cam, P, visual_dim) add singleton batch axis

        # Concatenate and z-score normalize proprioception fields into a batched (1, d_prop) float32 tensor.
        prop_raw = raw_obs["proprio"]                                         # raw physical proprio dict, tensor, or flat vector
        if isinstance(prop_raw, Mapping):                                     # {field: (d_k,)} raw physical units -> concat & z-score
            parts = {k: np.asarray(prop_raw[k], dtype=np.float32)[None, :] for k in self.proprio_keys}  # (1, d_k) per field
            prop_vec = concat_proprio(parts, self.proprio_keys)[0]            # (d_prop,) concatenated raw physical vector
            if self.stats is not None:                                        # z-score normalize into model proprio units
                prop_vec = self.stats.normalize_proprio(prop_vec, self.proprio_keys)  # (d_prop,) zero-mean unit-std per dim
            prop = torch.from_numpy(np.asarray(prop_vec, dtype=np.float32)).unsqueeze(0)  # (1, d_prop) float32
        elif torch.is_tensor(prop_raw):                                       # pre-formatted tensor (assumed already in model units)
            prop = prop_raw.float()                                           # ensure float32 dtype
            if prop.ndim == 1:                                                # unbatched (d_prop,) vector
                prop = prop.unsqueeze(0)                                      # (1, d_prop) add singleton batch axis
        else:
            prop_vec = np.asarray(prop_raw, dtype=np.float32)                 # flat numpy proprio vector
            if self.stats is not None and self.proprio_keys:                  # z-score normalize when stats and key layout are known
                prop_vec = self.stats.normalize_proprio(prop_vec, self.proprio_keys)  # (d_prop,) model proprio units
            prop = torch.from_numpy(prop_vec).unsqueeze(0) if prop_vec.ndim == 1 else torch.from_numpy(prop_vec)  # (1, d_prop) float32

        return {"visual": vis.to(self.device), "proprio": prop.to(self.device)}  # move prepared obs tensors onto runtime device

    @torch.no_grad()
    def init_belief(
        self,
        raw_obs: Mapping[str, Any],
        *,
        camera_indices: Sequence[int] | None = None,
    ) -> Belief:
        """Encode initial frame and initialize persistent belief ``K_0``."""
        obs = self._prepare_obs(raw_obs, camera_indices=camera_indices)       # convert initial raw frame + proprio into device tensors
        return self.world_model.init_belief(obs, camera_indices=camera_indices)  # project K_init and refine via C on O_0 -> Belief(K_0)

    @torch.no_grad()
    def act(self, belief: Belief) -> tuple[np.ndarray, PlanResult]:
        """Plan from ``belief`` and return ``(env_action_chunk (frameskip, action_dim), PlanResult)``."""
        # Verify Policy and cached goal text are initialized before planning.
        if self.policy is None:                                               # acting requires a loaded Policy plugin
            raise RuntimeError("KeeperAgent.act requires a Policy")
        if self._prompt is None or self._G_llm is None or self._G_mask is None:  # guard against missing set_goal() call
            raise RuntimeError("call KeeperAgent.set_goal(prompt) before act()")
        # Run receding-horizon rollout ranking in normalized model units, then convert back to raw env units.
        plan = self.planner.plan(                                             # N x H rollouts + single batched V pass -> PlanResult
            belief,
            world_model=self.world_model,
            policy=self.policy,
            G_llm=self._G_llm,
            G_mask=self._G_mask,
            prompt=self._prompt,
            value_head=self.value_head,
            encoder=self.encoder,
        )
        chunk_norm = plan.action.detach().cpu().float().numpy()               # (frameskip, action_dim) quantile-normalized model units
        chunk_env = self.stats.denormalize_actions(chunk_norm) if self.stats is not None else chunk_norm  # (frameskip, action_dim) env units
        return chunk_env, plan

    @torch.no_grad()
    def step_belief(
        self,
        belief: Belief,
        executed_chunk_env: np.ndarray | torch.Tensor,
        next_raw_obs: Mapping[str, Any] | None,
        *,
        camera_indices: Sequence[int] | None = None,
        record_diagnostics: bool = False,
    ) -> Belief:
        """Advance belief with the executed env chunk and resulting sensor frame (or predict-only if ``next_raw_obs is None``)."""
        # Normalize the executed env action chunk into model units and advance belief via Predictor P.
        if torch.is_tensor(executed_chunk_env):                               # accept either PyTorch tensor or numpy array
            chunk = executed_chunk_env.detach().cpu().float().numpy()         # (frameskip, action_dim) float32 raw env units
        else:
            chunk = np.asarray(executed_chunk_env, dtype=np.float32)          # (frameskip, action_dim) float32 raw env units
        chunk_norm = self.stats.normalize_actions(chunk) if self.stats is not None else chunk  # (frameskip, action_dim) model action units
        a_tensor = torch.as_tensor(chunk_norm, dtype=torch.float32, device=self.device).unsqueeze(0)  # (1, frameskip, action_dim) on device
        pred_belief = self.world_model.predict(belief, a_tensor)              # prior belief K_hat_{t+1} = P(K_t, a_t)
        # Fuse the resulting sensor observation via Corrector C (or keep P's prior under sensor dropout).
        if next_raw_obs is None:                                              # sensor dropout / occlusion: P's prediction stands uncorrected
            return pred_belief
        obs = self._prepare_obs(next_raw_obs, camera_indices=camera_indices)  # convert next raw sensor frame into device tensors
        return self.world_model.correct(                                      # posterior belief K_{t+1} = C(K_hat_{t+1}, O_{t+1})
            pred_belief,
            obs,
            camera_indices=camera_indices,
            record_diagnostics=record_diagnostics,
        )
