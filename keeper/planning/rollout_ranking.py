"""Horizon-agnostic receding-horizon rollout-ranking planner (docs/keeper_architecture.md §3.8).

Every replan at current belief ``K_t`` runs three steps:

1. Expand ``K_t`` into ``N`` parallel candidate rollouts.
2. Roll out ``H_plan`` closed-loop imagined steps using ``π`` and ``P``:
       a_tau ~ policy.sample(K_hat_tau, G_llm, G_mask)
       K_hat_{tau+1} = world_model.predict(K_hat_tau, a_tau)
3. Score all ``N`` terminal states ``K_hat_H`` in **one batched pass** through
   ``unnorm(D_vis(K_hat_H)) -> frozen VLMEncoder.encode_multimodal -> ValueHead.score``,
   and return the first action chunk ``a_0`` of the highest-scoring rollout.

When ``n_samples == 1`` (or ``value_head is None``), short-circuits cleanly to
raw policy ``π`` with zero VLM value overhead.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import time
from typing import Any

from omegaconf import OmegaConf
import torch

from keeper.encoders.base import VLMEncoder
from keeper.models.policies.base import Policy
from keeper.models.values.base import ValueHead
from keeper.models.world_model import Belief, WorldModel

from .config import RolloutPlannerConfig


@dataclass
class PlanResult:
    """Winning normalized action chunk and diagnostics from one replan cycle."""

    action: torch.Tensor                                          # (frameskip, action_dim) normalized winning first chunk
    best_index: int                                               # index of winning rollout in [0, N)
    scores: torch.Tensor | None                                   # (N,) float32 terminal scores, or None when N == 1 / no V
    plan_ms: float                                                # wall-clock replan time in milliseconds


class RolloutRankingPlanner:
    """Simple rollout-ranking MPC over closed-loop ``(Policy, WorldModel)`` rollouts scored by ``ValueHead``."""

    def __init__(self, cfg: RolloutPlannerConfig | None = None):
        """Store ``RolloutPlannerConfig``."""
        self.cfg = RolloutPlannerConfig() if cfg is None else cfg

    @classmethod
    def from_config(cls, cfg: RolloutPlannerConfig | Mapping[str, Any]) -> "RolloutRankingPlanner":
        """Build ``RolloutRankingPlanner`` from a dataclass or mapping, rejecting unknown keys."""
        if isinstance(cfg, RolloutPlannerConfig):
            return cls(cfg)
        resolved = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(RolloutPlannerConfig), dict(cfg)))
        return cls(resolved)

    @torch.no_grad()
    def plan(
        self,
        belief: Belief,
        *,
        world_model: WorldModel,
        policy: Policy,
        G_llm: torch.Tensor,
        G_mask: torch.Tensor,
        prompt: str,
        value_head: ValueHead | None = None,
        encoder: VLMEncoder | None = None,
    ) -> PlanResult:
        """Select the best first action chunk ``(frameskip, action_dim)`` from single-episode ``belief`` (B=1)."""
        if len(belief) != 1:
            raise ValueError(f"RolloutRankingPlanner.plan expects batch size 1 belief, got {len(belief)}")
        t0 = time.perf_counter()
        N = self.cfg.n_samples
        H = self.cfg.horizon

        # Raw policy fast path: N == 1 or no ValueHead attached.
        if N == 1 or value_head is None:
            a0 = policy.sample(belief.K, G_llm, G_mask, noise_scale=self.cfg.noise_scale)  # (1, frameskip, d_a)
            return PlanResult(
                action=a0[0],
                best_index=0,
                scores=None,
                plan_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if encoder is None:
            raise ValueError("RolloutRankingPlanner requires an encoder when n_samples > 1 and value_head is provided")

        # 1. Expand belief and cached text features across N parallel candidate rollouts.
        cur = belief.expand_one(0, N)                                     # K: (N, n_K, d_K) view
        G_n = G_llm[:1].expand(N, -1, -1, -1)                             # (N, n_taps, L_g, text_dim) view
        M_n = G_mask[:1].expand(N, -1)                                    # (N, L_g) view

        # 2. Closed-loop imagination for H steps (no observations).
        first_chunks: torch.Tensor | None = None
        for tau in range(H):
            a_tau = policy.sample(cur.K, G_n, M_n, noise_scale=self.cfg.noise_scale)  # (N, frameskip, d_a)
            if tau == 0:
                first_chunks = a_tau
            cur = world_model.predict(cur, a_tau)                         # (N, n_K, d_K)

        assert first_chunks is not None

        # 3. Single batched VLM + Value Tower evaluation on all N terminal imagined states.
        O_hat_raw = world_model.decode_visual_raw(cur.K)                  # (N, n_cam, P, visual_dim) raw projector scale
        H_vlm, H_mask = encoder.encode_multimodal(O_hat_raw, [prompt] * N)
        scores = value_head.score(cur.K, H_vlm, H_mask).float()           # (N,) float32
        best_idx = int(scores.argmax().item())
        return PlanResult(
            action=first_chunks[best_idx],
            best_index=best_idx,
            scores=scores,
            plan_ms=(time.perf_counter() - t0) * 1000.0,
        )
