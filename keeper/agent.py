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
    run_path = Path(run_dir)
    cfg = OmegaConf.load(run_path / "config.yaml")
    pol_cfg = OmegaConf.to_container(cfg.model.policy, resolve=True)
    policy = build_policy(pol_cfg)
    payload = torch.load(run_path / "checkpoints" / checkpoint, map_location="cpu", weights_only=True)
    stripped = {
        (k.removeprefix("policy.") if k.startswith("policy.") else k): v
        for k, v in payload["model"].items()
    }
    load_model_state(policy, stripped)
    _freeze_module(policy)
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
        self.device = torch.device(device)
        self.cameras = tuple(cameras)
        self.proprio_keys = tuple(proprio_keys)
        self.stats = stats

        self.encoder = encoder
        if isinstance(self.encoder, nn.Module):
            _freeze_module(self.encoder)
            self.encoder.to(self.device)

        self.world_model = world_model
        # Share the single runtime VLMEncoder inside WorldModel so VRAM never holds two copies.
        if self.encoder is not None:
            self.world_model.encoder = self.encoder
        _freeze_module(self.world_model)
        self.world_model.to(self.device)

        self.policy = policy
        if isinstance(self.policy, nn.Module):
            _freeze_module(self.policy)
            self.policy.to(self.device)

        self.value_head = value_head
        if isinstance(self.value_head, nn.Module):
            _freeze_module(self.value_head)
            self.value_head.to(self.device)

        self.planner = RolloutRankingPlanner() if planner is None else planner

        # Per-command cached text state populated by set_goal().
        self._prompt: str | None = None
        self._G_llm: torch.Tensor | None = None
        self._G_mask: torch.Tensor | None = None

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
        wm_path = Path(wm_run)
        wm_cfg = OmegaConf.load(wm_path / "config.yaml")
        wm = _load_frozen_world_model(wm_path, wm_checkpoint)

        # Resolve stats from the WM run folder unless overridden.
        if stats is None and (wm_path / "stats.json").is_file():
            stats = DatasetStats.load(wm_path / "stats.json")
        if stats is not None:
            wm.set_stats(stats)

        cameras = list(wm_cfg.data.cameras) if "cameras" in wm_cfg.data else [f"cam_{i}" for i in range(wm.cfg.num_cameras)]
        proprio_keys = list(wm_cfg.data.proprio_keys) if "proprio_keys" in wm_cfg.data else []

        policy = _load_frozen_policy(policy_run, policy_checkpoint) if policy_run is not None else None
        value_head = _load_frozen_value_head(value_run, value_checkpoint) if value_run is not None else None

        # Build ONE shared frozen VLMEncoder covering vision + text (unless caller injected one).
        if encoder is None:
            if encoder_cfg is not None:
                enc_dict = dict(encoder_cfg)
            else:
                # Prefer policy/value run's encoder config (carries text_layers) if available, else WM's encoder.
                src_run = value_run or policy_run
                if src_run is not None:
                    src_cfg = OmegaConf.load(Path(src_run) / "config.yaml")
                    enc_dict = dict(OmegaConf.to_container(src_cfg.model.encoder, resolve=True))
                else:
                    enc_dict = {"name": wm.cfg.encoder_name}
                    if wm.cfg.encoder_model_id:
                        enc_dict["model_id"] = wm.cfg.encoder_model_id
            enc_dict["load_vision"] = True
            enc_dict["load_text"] = (policy is not None or value_head is not None)
            enc_dict.setdefault("load_lm_head", False)
            encoder = build_encoder(enc_dict)

        planner = (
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
        if self.encoder is None:
            raise RuntimeError("KeeperAgent.set_goal requires a loaded VLMEncoder")
        self._prompt = prompt
        self._G_llm, self._G_mask = self.encoder.encode_text(prompt)      # (1, n_taps, L_g, text_dim), (1, L_g)

    def _prepare_obs(
        self,
        raw_obs: Mapping[str, Any],
        *,
        camera_indices: Sequence[int] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Convert raw env observation dict ``{rgb, proprio}`` into device tensors matching ``WorldModel``."""
        rgb = raw_obs["rgb"]
        if isinstance(rgb, Mapping):                                      # {cam_name: (H, W, 3) uint8}
            cam_names = self.cameras if camera_indices is None else [self.cameras[i] for i in camera_indices]
            rgb_arr = np.stack([np.asarray(rgb[c], dtype=np.uint8) for c in cam_names], axis=0)  # (n_cam, H, W, 3)
            vis = torch.from_numpy(np.ascontiguousarray(np.transpose(rgb_arr, (0, 3, 1, 2)))).unsqueeze(0)  # (1, n_cam, 3, H, W)
        elif torch.is_tensor(rgb):
            vis = rgb if rgb.ndim in (4, 5) else rgb.unsqueeze(0)
        else:
            arr = np.asarray(rgb)
            if arr.ndim == 4 and arr.shape[-1] == 3:                      # (n_cam, H, W, 3) -> (1, n_cam, 3, H, W)
                vis = torch.from_numpy(np.ascontiguousarray(np.transpose(arr, (0, 3, 1, 2)))).unsqueeze(0)
            else:
                vis = torch.from_numpy(arr)
                if vis.ndim == 3:
                    vis = vis.unsqueeze(0)

        prop_raw = raw_obs["proprio"]
        if isinstance(prop_raw, Mapping):                                 # {field: (d_k,)} -> concat & normalize
            parts = {k: np.asarray(prop_raw[k], dtype=np.float32)[None, :] for k in self.proprio_keys}
            prop_vec = concat_proprio(parts, self.proprio_keys)[0]        # (d_prop,)
            if self.stats is not None:
                prop_vec = self.stats.normalize_proprio(prop_vec, self.proprio_keys)
            prop = torch.from_numpy(np.asarray(prop_vec, dtype=np.float32)).unsqueeze(0)  # (1, d_prop)
        elif torch.is_tensor(prop_raw):
            prop = prop_raw.float()
            if prop.ndim == 1:
                prop = prop.unsqueeze(0)
        else:
            prop_vec = np.asarray(prop_raw, dtype=np.float32)
            if self.stats is not None and self.proprio_keys:
                prop_vec = self.stats.normalize_proprio(prop_vec, self.proprio_keys)
            prop = torch.from_numpy(prop_vec).unsqueeze(0) if prop_vec.ndim == 1 else torch.from_numpy(prop_vec)

        return {"visual": vis.to(self.device), "proprio": prop.to(self.device)}

    @torch.no_grad()
    def init_belief(
        self,
        raw_obs: Mapping[str, Any],
        *,
        camera_indices: Sequence[int] | None = None,
    ) -> Belief:
        """Encode initial frame and initialize persistent belief ``K_0``."""
        obs = self._prepare_obs(raw_obs, camera_indices=camera_indices)
        return self.world_model.init_belief(obs, camera_indices=camera_indices)

    @torch.no_grad()
    def act(self, belief: Belief) -> tuple[np.ndarray, PlanResult]:
        """Plan from ``belief`` and return ``(env_action_chunk (frameskip, action_dim), PlanResult)``."""
        if self.policy is None:
            raise RuntimeError("KeeperAgent.act requires a Policy")
        if self._prompt is None or self._G_llm is None or self._G_mask is None:
            raise RuntimeError("call KeeperAgent.set_goal(prompt) before act()")
        plan = self.planner.plan(
            belief,
            world_model=self.world_model,
            policy=self.policy,
            G_llm=self._G_llm,
            G_mask=self._G_mask,
            prompt=self._prompt,
            value_head=self.value_head,
            encoder=self.encoder,
        )
        chunk_norm = plan.action.detach().cpu().float().numpy()           # (frameskip, action_dim) model units
        chunk_env = self.stats.denormalize_actions(chunk_norm) if self.stats is not None else chunk_norm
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
        if torch.is_tensor(executed_chunk_env):
            chunk = executed_chunk_env.detach().cpu().float().numpy()
        else:
            chunk = np.asarray(executed_chunk_env, dtype=np.float32)
        chunk_norm = self.stats.normalize_actions(chunk) if self.stats is not None else chunk
        a_tensor = torch.as_tensor(chunk_norm, dtype=torch.float32, device=self.device).unsqueeze(0)  # (1, fs, d_a)
        pred_belief = self.world_model.predict(belief, a_tensor)
        if next_raw_obs is None:                                          # sensor dropout: P's prediction stands
            return pred_belief
        obs = self._prepare_obs(next_raw_obs, camera_indices=camera_indices)
        return self.world_model.correct(
            pred_belief,
            obs,
            camera_indices=camera_indices,
            record_diagnostics=record_diagnostics,
        )
