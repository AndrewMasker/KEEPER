"""Dataset-agnostic episode records, source protocol, and deterministic split/no-op utilities.

Kept strictly free of ``torch``, ``h5py``, ``keeper.models.*``, and
``keeper.encoders.*`` imports so any dataset plugin can implement
``EpisodeSource`` with zero ML or simulator dependencies (see AGENTS.md).

How data plugins fit into KEEPER::

    keeper/data/sources/<name>/
      config.py    torch-free dataclass inheriting BaseDataConfig
      source.py    EpisodeSource implementation (discovery + lazy RGB/action/proprio reads)
      __init__.py  exports build(cfg) -> EpisodeSource

Everything downstream—``DatasetStats`` (keeper/data/stats.py),
``WindowDataset`` and ``MixtureWindowDataset`` (keeper/data/datasets.py),
offline SmolVLM caching (keeper/data/cache.py), and demo inspection
(keeper/data/inspect.py)—operates strictly through this interface.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class EpisodeMeta:
    """Compact, pickle-safe metadata for one trajectory episode (no open file handles).

    ``cache_rel_path`` and ``source_rel_path`` always use POSIX forward slashes
    so external-SSD caches stay portable across Linux, macOS, and Windows.
    """

    source: str                                                   # dataset plugin name, e.g. "libero"
    subset: str                                                   # logical subset/suite within source, e.g. "libero_90"
    task: str                                                     # canonical task identifier
    episode_id: str                                               # episode identifier within the task, e.g. "demo_0"
    prompt: str                                                   # natural-language instruction ("" if unlabeled)
    length: int                                                   # raw episode length T in env steps
    cache_rel_path: str                                           # POSIX relative path under cache root (<source>/<subset>/<task>_tokens.h5)
    source_rel_path: str = ""                                     # optional POSIX relative path under data root for cache audit attrs
    locator: Any = None                                           # opaque, picklable source locator (never serialized to cache/stats)
    success: bool = True                                          # episode success indicator (True for expert demos; True/False for online rollouts)
    outcome: str = "demo"                                         # outcome category: "demo" | "online_success" | "online_failure"
    noise_level: float = 0.0                                      # exploration noise level used when collecting online rollouts


@dataclass
class EpisodeData:
    """One full episode loaded in memory (for inspection, replay, or debugging)."""

    meta: EpisodeMeta                                             # portable episode identity and prompt
    actions: np.ndarray                                           # (T, action_dim) float32 raw env actions
    proprio: np.ndarray                                           # (T, d_prop) float32 concatenated requested proprio
    proprio_parts: dict[str, np.ndarray]                          # raw per-field float32 arrays keyed by proprio_keys
    dones: np.ndarray                                             # (T,) bool
    rewards: np.ndarray                                           # (T,) float32
    rgb: np.ndarray | None = None                                 # (T, n_cam, H, W, 3) uint8 upright, un-mirrored RGB if loaded
    extra: dict[str, Any] = field(default_factory=dict)           # optional source-specific fields (e.g. MuJoCo "states")


@runtime_checkable
class EpisodeSource(Protocol):
    """Duck-typed contract every dataset plugin under ``keeper/data/sources/<name>/`` implements.

    Implementations own all format-specific details (file layout, camera key
    mapping, orientation flips, prompt extraction, and lazy per-worker file
    handles) and return **upright, un-mirrored** ``uint8`` RGB frames alongside
    raw physical actions and proprioception.
    """

    name: str                                                     # matches module name under keeper/data/sources/<name>/
    cfg: Any                                                      # resolved dataset config (inheriting BaseDataConfig)
    control_hz: float                                             # env control rate in Hz (used by inspect summaries/GIFs)
    all_proprio_keys: tuple[str, ...]                             # every proprioception field this source can supply

    def discover_episodes(
        self,
        subsets: Sequence[str] | None = None,
        *,
        max_tasks: int | None = None,
        max_episodes_per_task: int | None = None,
    ) -> list[EpisodeMeta]:
        """Discover episodes in deterministic sorted order without loading RGB frames."""
        ...

    def get_splits(self) -> tuple[list[EpisodeMeta], dict[str, list[EpisodeMeta]]]:
        """Return ``(train_episodes, named_val_splits)`` for this source's config."""
        ...

    def read_actions(self, ep: EpisodeMeta, indices: np.ndarray | None = None) -> np.ndarray:
        """Read raw env actions ``(len, action_dim)`` float32 for ``ep`` (full episode when ``indices is None``)."""
        ...

    def read_proprio(
        self,
        ep: EpisodeMeta,
        proprio_keys: Sequence[str],
        indices: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Read requested proprioception fields as ``{key: (len, d_k) float32}``, failing loudly if absent."""
        ...

    def read_rgb(
        self,
        ep: EpisodeMeta,
        cameras: Sequence[str],
        indices: np.ndarray | None = None,
    ) -> np.ndarray:
        """Read upright, un-mirrored RGB frames ``(len, n_cam, H, W, 3)`` uint8."""
        ...

    def read_episode(
        self,
        ep: EpisodeMeta,
        *,
        cameras: Sequence[str] | None = None,
        proprio_keys: Sequence[str] | None = None,
        load_rgb: bool = True,
    ) -> EpisodeData:
        """Read one complete episode into memory (for inspection and optional simulator replay)."""
        ...

    def close(self) -> None:
        """Close any per-worker open file handles held by this source."""
        ...


def derive_split_seed(base_seed: int, *parts: object) -> int:
    """Derive a deterministic 64-bit unsigned seed from ``base_seed`` and ``parts`` via BLAKE2b.

    Unlike Python's salted ``hash()``, this produces the exact same seed across
    processes, Python versions, and operating systems, and keeps each task's
    train/val partition invariant to which *other* tasks or subsets are loaded.
    """
    # Hash the pipe-delimited identity tuple into 8 bytes so seeds are reproducible across runs and OSes.
    payload = "|".join([str(base_seed), *(str(p) for p in parts)]).encode("utf-8")  # canonical UTF-8 key
    digest = hashlib.blake2b(payload, digest_size=8).digest()                       # 64-bit cryptographic digest (unsalted)
    return int.from_bytes(digest, "little")                                         # unsigned 64-bit int for NumPy Generator


def split_episodes_by_task(
    episodes: Sequence[EpisodeMeta],
    *,
    val_fraction: float,
    seed: int = 0,
) -> tuple[list[EpisodeMeta], list[EpisodeMeta]]:
    """Deterministically and randomly partition each task's episodes into ``(train, val)``.

    Episodes are grouped by ``(ep.source, ep.subset, ep.task)``. Within each
    group of ``n`` episodes, ``n_val = max(1, round(n * val_fraction))``
    episodes (when ``val_fraction > 0`` and ``n >= 2``) are sampled uniformly
    without replacement using a per-task BLAKE2b seed derived from ``seed``.
    Original episode order is preserved within each returned split.
    """
    if not 0.0 <= val_fraction < 1.0:                                               # guard invalid or 100%-val split fractions
        raise ValueError(f"val_fraction must be in [0, 1); got {val_fraction}")
    if val_fraction == 0.0 or not episodes:                                         # fast path: keep everything in train
        return list(episodes), []

    # Group episodes by (source, subset, task) while preserving first-seen task and episode order.
    groups: dict[tuple[str, str, str], list[EpisodeMeta]] = {}                      # insertion-ordered map of task -> episodes
    for ep in episodes:
        key = (ep.source, ep.subset, ep.task)                                       # globally unique task identity
        groups.setdefault(key, []).append(ep)                                       # append in original discovery order

    # Sample held-out episodes independently per task using a BLAKE2b-derived RNG so adding other tasks never shifts a split.
    train_out: list[EpisodeMeta] = []                                               # accumulated training episodes
    val_out: list[EpisodeMeta] = []                                                 # accumulated held-out validation episodes
    for (source, subset, task), group in groups.items():
        n = len(group)                                                              # total episodes available for this task
        n_val = max(1, int(round(n * val_fraction))) if n >= 2 else 0               # need >= 2 episodes to keep at least 1 in train
        if n_val == 0:                                                              # singleton task: keep the lone episode in train
            train_out.extend(group)
            continue
        rng = np.random.default_rng(derive_split_seed(seed, source, subset, task))  # deterministic per-task PRNG
        perm = rng.permutation(n)                                                   # random per-task order, invariant to other tasks
        val_idx = set(int(i) for i in perm[:n_val])                                 # disjoint held-out indices
        for idx, ep in enumerate(group):                                            # walk in original order so both splits stay sorted
            if idx in val_idx:
                val_out.append(ep)                                                  # assign to held-out val split
            else:
                train_out.append(ep)                                                # assign to training split
    return train_out, val_out


def detect_noop_steps(actions: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Return a ``(T,)`` boolean mask marking teleoperation no-op steps in ``actions``.

    For multi-DOF manipulation actions ``(T, action_dim >= 2)`` whose trailing
    dimension is a gripper command, a transition is a no-op when:
    1. Every non-gripper delta ``actions[t, :-1]`` has ``|a| < eps``, AND
    2. Either ``t == 0`` (initial settling frame) or ``actions[t, -1]`` is
       unchanged from ``actions[t - 1, -1]``.

    Steps where the arm is stationary while opening/closing the gripper are
    **kept** (never treated as no-ops). For 1-D actions ``(T, 1)``, marks steps
    with ``|actions[t, 0]| < eps``.
    """
    if actions.ndim != 2 or actions.shape[1] < 1:                                   # require 2D (T, action_dim) array
        raise ValueError(f"expected 2D actions (T, action_dim >= 1), got shape {tuple(actions.shape)}")
    t = actions.shape[0]                                                            # episode length T in env steps
    if t == 0:                                                                      # empty trajectory -> empty mask
        return np.zeros((0,), dtype=bool)
    if actions.shape[1] == 1:                                                       # 1-D action space has no separate gripper channel
        return np.abs(actions[:, 0]) < eps                                          # (T,) bool: scalar action below threshold

    # Multi-DOF manipulation: treat a step as a no-op only when the arm is still AND the gripper did not toggle.
    arm_still = np.max(np.abs(actions[:, :-1]), axis=-1) < eps                      # (T,) bool: all non-gripper deltas within eps
    gripper_same = np.ones((t,), dtype=bool)                                        # (T,) bool: step 0 has no prior gripper state
    if t > 1:                                                                       # compare consecutive gripper commands for t >= 1
        gripper_same[1:] = np.abs(actions[1:, -1] - actions[:-1, -1]) < eps         # (T - 1,) bool: gripper command unchanged
    return arm_still & gripper_same                                                 # (T,) bool: True only if both arm and gripper idle


def concat_proprio(parts: Mapping[str, np.ndarray], proprio_keys: Sequence[str]) -> np.ndarray:
    """Concatenate per-field proprio arrays in exact ``proprio_keys`` order -> ``(T, d_prop)`` float32."""
    if not proprio_keys:                                                            # guard empty key list before np.concatenate
        raise ValueError("proprio_keys must be non-empty")
    return np.concatenate([parts[k] for k in proprio_keys], axis=-1).astype(np.float32, copy=False)  # (..., d_prop) float32


def cache_file_for_episode(cache_root: str | Path, ep: EpisodeMeta) -> Path:
    """Resolve an episode's portable POSIX ``cache_rel_path`` under ``cache_root``."""
    return Path(cache_root) / Path(*ep.cache_rel_path.split("/"))                   # split POSIX slashes into OS-native Path segments

