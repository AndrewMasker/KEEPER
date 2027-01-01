"""Stage-3 online rollout buffer plugin (loaded by ``keeper.registry.build_data_source``)."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .config import ROLLOUT_OUTCOMES, RolloutDataConfig


def build(cfg: RolloutDataConfig | Mapping[str, Any]):
    """Build a ``RolloutSource`` from a ``RolloutDataConfig`` or mapping."""
    from .source import RolloutSource                             # lazy: keeps config imports h5py-free

    return RolloutSource(cfg)


def build_cli_source(
    *,
    root: str | Path | None = None,
    subsets: Sequence[str] | None = None,
    max_tasks: int | None = None,
    max_episodes_per_task: int | None = None,
    flip_vertical: bool = True,                                   # ignored: rollouts are already stored upright
):
    """Build a ``RolloutSource`` from generic CLI arguments (for ``keeper.data.cache`` / ``keeper.data.inspect``)."""
    from keeper.data.config import ENV_DATA_ROOT, resolve_data_path
    from .source import RolloutSource

    _ = flip_vertical
    resolved_root = resolve_data_path(root, ENV_DATA_ROOT, "data/rollouts")
    cfg = RolloutDataConfig(
        root=str(resolved_root),
        subsets=list(subsets) if subsets else list(ROLLOUT_OUTCOMES),
        val_subsets=[],
        max_tasks=max_tasks,
        max_episodes_per_task=max_episodes_per_task,
    )
    return RolloutSource(cfg)


def write_rollout_episode(*args: Any, **kwargs: Any):
    """Append one online rollout episode into ``<root>/<outcome>/<task>_rollouts.h5``."""
    from .source import write_rollout_episode as _write

    return _write(*args, **kwargs)


__all__ = ["ROLLOUT_OUTCOMES", "RolloutDataConfig", "build", "build_cli_source", "write_rollout_episode"]
