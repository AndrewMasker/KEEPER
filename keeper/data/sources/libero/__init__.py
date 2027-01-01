"""LIBERO data source plugin (loaded by ``keeper.registry.build_data_source``).

- ``config.py``: torch-free ``LiberoDataConfig`` and suite/camera/proprio constants
- ``source.py``: ``LiberoSource`` implementing ``EpisodeSource`` plus HDF5 helpers
- ``download.py``: resumable HuggingFace LIBERO HDF5 downloader
- ``replay.py``: lazy-imported MuJoCo replay hook for ``keeper.data.inspect``
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .config import DEFAULT_CAMERAS, DEFAULT_PROPRIO_KEYS, LIBERO_HZ, LiberoDataConfig


def build(cfg: LiberoDataConfig | Mapping[str, Any]):
    """Build a ``LiberoSource`` from a ``LiberoDataConfig`` or plain config mapping."""
    from .source import LiberoSource                            # lazy: keeps config imports free of h5py/numpy

    return LiberoSource(cfg)


def build_cli_source(
    *,
    root: str | Path | None = None,
    subsets: Sequence[str] | None = None,
    max_tasks: int | None = None,
    max_episodes_per_task: int | None = None,
    flip_vertical: bool = True,
):
    """Build a ``LiberoSource`` from generic CLI arguments (expands ``'target'`` / ``'all'`` suite aliases)."""
    from keeper.data.config import ENV_DATA_ROOT, resolve_data_path
    from .download import expand_suite_names
    from .source import LiberoSource

    resolved_root = resolve_data_path(root, ENV_DATA_ROOT, "data/libero")
    resolved_suites = expand_suite_names(subsets if subsets else ["libero_90"])
    cfg = LiberoDataConfig(
        root=str(resolved_root),
        suites=resolved_suites,
        val_suites=[],                                            # CLI utilities operate on explicitly requested suites
        flip_vertical=flip_vertical,
        max_tasks=max_tasks,
        max_episodes_per_task=max_episodes_per_task,
    )
    return LiberoSource(cfg)


def read_file_episode(
    file_path: str | Path,
    episode_id: str,
    *,
    flip_vertical: bool = True,
):
    """Read one episode directly from a LIBERO ``*_demo.hdf5`` file -> ``(EpisodeData, total, hz, cameras)``."""
    import h5py
    from .source import list_demo_keys, read_demo

    path = Path(file_path).expanduser()
    demo_key = episode_id if str(episode_id).startswith("demo_") else f"demo_{episode_id}"
    with h5py.File(path, "r") as f:
        total = len(list_demo_keys(f))
    ep = read_demo(
        path,
        demo_key,
        suite=path.parent.name,
        cameras=DEFAULT_CAMERAS,
        proprio_keys=DEFAULT_PROPRIO_KEYS,
        flip_vertical=flip_vertical,
        load_rgb=True,
    )
    return ep, total, LIBERO_HZ, DEFAULT_CAMERAS


__all__ = ["LiberoDataConfig", "build", "build_cli_source", "read_file_episode"]
