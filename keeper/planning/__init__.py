"""Receding-horizon planners for KEEPER."""

from typing import Any

from .config import RolloutPlannerConfig

__all__ = ["PlanResult", "RolloutPlannerConfig", "RolloutRankingPlanner"]


def __getattr__(name: str) -> Any:
    """Lazily re-export PyTorch planner classes so ``keeper.planning.config`` stays torch-free."""
    if name in ("PlanResult", "RolloutRankingPlanner"):
        from . import rollout_ranking

        return getattr(rollout_ranking, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
