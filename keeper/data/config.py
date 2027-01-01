"""Dataset-agnostic, torch-free configuration dataclasses for KEEPER's data layer.

Kept strictly ``torch``-free (and free of HDF5/dataset libraries) so Hydra
schemas register and validate without importing PyTorch, HuggingFace
transformers, or dataset-specific dependencies (see AGENTS.md).

Dataset-specific schemas (such as ``LiberoDataConfig`` in
keeper/data/sources/libero/config.py) inherit ``BaseDataConfig`` and add only
their own source-specific fields and allowlists.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any, Optional

ENV_DATA_ROOT = "KEEPER_DATA_ROOT"                                # optional env var for portable external-SSD data path
ENV_CACHE_DIR = "KEEPER_CACHE_DIR"                                # optional env var for portable external-SSD cache path


def resolve_data_path(path: str | Path | None, env_var: str, fallback: str) -> Path:
    """Resolve an explicit path, falling back to ``os.environ[env_var]`` then ``fallback``.

    Using explicit paths (or ``KEEPER_DATA_ROOT`` / ``KEEPER_CACHE_DIR``) with
    ``pathlib.Path`` keeps external-SSD datasets portable across Linux, macOS,
    and Windows without storing host-specific paths inside data files.
    """
    if path is not None and str(path):
        return Path(path).expanduser()
    env_val = os.environ.get(env_var)
    if env_val:
        return Path(env_val).expanduser()
    return Path(fallback).expanduser()


@dataclass
class BaseDataConfig:
    """Shared settings inherited by every single-source dataset config under ``keeper/data/sources/``."""

    name: str = ""                                                # dataset source module name under keeper/data/sources/<name>/
    root: str = "data"                                            # dataset root directory (or SSD mount)
    use_cache: bool = False                                       # False: read raw RGB from source; True: read cached VLM tokens
    cache: str = "data/cache/smolvlm256m"                         # offline token cache root + stats.json
    cache_stride: int = 1                                         # frame stride of cached tokens (1 = every frame, any window start)
    cameras: list[str] = field(default_factory=list)              # ordered logical camera names
    proprio_keys: list[str] = field(default_factory=list)         # ordered proprioception fields concatenated into obs["proprio"]
    action_dim: int = 7                                           # width of raw per-step action vectors
    frameskip: int = 4                                            # env steps per chunk (uniform across P and pi)
    filter_noops: bool = False                                    # False: true env rate (WM); True: drop stationary no-ops (policy)
    noop_eps: float = 1e-4                                        # max abs delta threshold for no-op detection
    val_fraction: float = 0.0                                     # per-task random holdout fraction into "train_heldout" val split
    val_split_seed: int = 0                                       # deterministic seed for random per-task val_fraction holdout
    max_tasks: Optional[int] = None                               # cap tasks per subset (smoke tests)
    max_episodes_per_task: Optional[int] = None                   # cap episodes per task (low-data ablations / smoke tests)

    @property
    def num_cameras(self) -> int:
        """Number of configured camera views."""
        return len(self.cameras)

    def __post_init__(self) -> None:
        """Reject invalid split, camera, proprio, stride, or cap settings at construction."""
        if not self.name:
            raise ValueError("data.name must be a non-empty dataset source name")
        if not 0.0 <= self.val_fraction < 1.0:
            raise ValueError(f"data.val_fraction must be in [0, 1); got {self.val_fraction}")
        if not self.cameras:
            raise ValueError("data.cameras must contain at least one camera")
        if len(set(self.cameras)) != len(self.cameras):
            raise ValueError(f"data.cameras must not contain duplicates; got {self.cameras!r}")
        if not self.proprio_keys:
            raise ValueError("data.proprio_keys must contain at least one proprioception field")
        if len(set(self.proprio_keys)) != len(self.proprio_keys):
            raise ValueError(f"data.proprio_keys must not contain duplicates; got {self.proprio_keys!r}")
        if self.action_dim < 1:
            raise ValueError(f"data.action_dim must be >= 1; got {self.action_dim}")
        if self.frameskip < 1:
            raise ValueError(f"data.frameskip must be >= 1; got {self.frameskip}")
        if self.cache_stride < 1:
            raise ValueError(f"data.cache_stride must be >= 1; got {self.cache_stride}")
        if self.frameskip % self.cache_stride != 0:
            raise ValueError(f"data.frameskip ({self.frameskip}) must be divisible by data.cache_stride ({self.cache_stride})")
        if self.use_cache and self.filter_noops and self.cache_stride != 1:
            raise ValueError("data.filter_noops=True with use_cache=True requires data.cache_stride=1 "
                             "(every env frame must be cached to drop arbitrary no-op steps)")
        if self.noop_eps < 0.0:
            raise ValueError(f"data.noop_eps must be >= 0; got {self.noop_eps}")
        if self.max_tasks is not None and self.max_tasks < 1:
            raise ValueError(f"data.max_tasks must be >= 1 or None; got {self.max_tasks}")
        if self.max_episodes_per_task is not None and self.max_episodes_per_task < 1:
            raise ValueError(f"data.max_episodes_per_task must be >= 1 or None; got {self.max_episodes_per_task}")


@dataclass
class MixtureSourceEntry:
    """One weighted training source entry inside ``MixtureDataConfig.train``."""

    source: Any = None                                            # concrete source config (dataclass or dict with "name")
    weight: float = 1.0                                           # relative sampling weight across mixture entries (> 0)

    def __post_init__(self) -> None:
        """Reject missing source configs or non-positive mixture weights."""
        if self.source is None:
            raise ValueError("mixture entry must specify a non-null source config")
        if self.weight <= 0.0:
            raise ValueError(f"mixture entry weight must be > 0; got {self.weight}")


@dataclass
class MixtureDataConfig:
    """Compose multiple weighted training sources and named validation datasets.

    Each entry in ``train`` is a ``MixtureSourceEntry`` (any registered source
    config + relative sampling ``weight``), and ``val`` maps human-readable
    validation split names to source configs (for example ``{"libero_10": ...,
    "robomimic_val": ...}``).
    """

    name: str = "mixture"                                         # identifies mixture dispatch in build_datasets()
    train: list[MixtureSourceEntry] = field(default_factory=list)  # weighted training source configs
    val: dict[str, Any] = field(default_factory=dict)             # named validation source configs
    shared_stats: bool = True                                     # True: one train-only DatasetStats across sources; False: per-source
    mix_seed: int = 0                                             # deterministic seed for MixtureWindowDataset sampling
    epoch_size: Optional[int] = None                              # windows per epoch (None = sum of component dataset lengths)

    def __post_init__(self) -> None:
        """Reject invalid mixture name, empty train list, or non-positive epoch size."""
        if self.name != "mixture":
            raise ValueError(f"MixtureDataConfig.name must be 'mixture'; got {self.name!r}")
        if self.epoch_size is not None and self.epoch_size < 1:
            raise ValueError(f"data.epoch_size must be >= 1 or None; got {self.epoch_size}")
