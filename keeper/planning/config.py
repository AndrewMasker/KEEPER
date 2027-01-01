"""Typed, torch-free configuration dataclass for KEEPER's receding-horizon planner."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RolloutPlannerConfig:
    """Settings for simple closed-loop rollout ranking (docs/keeper_architecture.md §3.8).

    ``n_samples = 1`` reduces identically to raw policy ``π`` (skipping ``P``
    rollouts and ``V`` scoring). Scaling ``n_samples`` and ``horizon`` at test
    time requires zero architecture or checkpoint changes.
    """

    name: str = "rollout_ranking"                                 # planner name
    n_samples: int = 16                                           # parallel candidate rollouts N (>= 1; 1 = raw policy)
    horizon: int = 8                                              # test-time imagination horizon H_plan in chunks (>= 1)
    noise_scale: float = 1.0                                      # policy sampling noise scale (>= 0; 0 = deterministic)

    def __post_init__(self) -> None:
        """Validate sample count, horizon, and noise scale."""
        if self.name != "rollout_ranking":
            raise ValueError(f"RolloutPlannerConfig.name must be 'rollout_ranking'; got {self.name!r}")
        if self.n_samples < 1:
            raise ValueError(f"planner.n_samples must be >= 1; got {self.n_samples}")
        if self.horizon < 1:
            raise ValueError(f"planner.horizon must be >= 1; got {self.horizon}")
        if self.noise_scale < 0.0:
            raise ValueError(f"planner.noise_scale must be >= 0; got {self.noise_scale}")
