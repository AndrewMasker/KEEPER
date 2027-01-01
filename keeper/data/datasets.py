"""Dataset-agnostic PyTorch window datasets, weighted mixtures, and split builders.

Kept strictly free of ``keeper.models.*``, ``keeper.encoders.*``, and
``keeper.data.sources.*`` imports (see AGENTS.md). Concrete dataset plugins
are loaded dynamically through ``keeper.registry.build_data_source``.

How a training window is cut (``frameskip = 4``, ``num_frames = 3``)::

    env step:   0 1 2 3 | 4 5 6 7 | 8 9 10 11
    frames:     ^         ^         ^           frames 0, 4, 8 (start = 0)
    actions:    a0..a3    a4..a7    a8..a11     (3, 4, action_dim) chunked actions

- ``action[i]`` (shape ``(frameskip, action_dim)``) is the chunk of
  ``frameskip`` env actions that follows observation ``i`` and transitions
  frame ``i`` to frame ``i + 1``. The trailing chunk at frame
  ``num_frames - 1`` is included so both Stage-1 world-model training (using
  ``action[:-1]``) and Stage-2 policy training (supervising ``pi`` on every
  frame) share the exact same loader.
- When ``cache_stride == 1`` (default), windows may start on **any** env frame
  ``0, 1, 2, ..., T - span``. When ``use_cache=True`` and ``cache_stride > 1``,
  window starts step by ``cache_stride`` so every sampled observation lands on
  a cached frame index.

Canonical batch item layout::

    {
        "obs": {
            "visual": Tensor,        # (T_w, n_cam, 3, H, W) uint8 OR (T_w, n_cam, n_patches, d_vlm) float32
            "proprio": Tensor,       # (T_w, d_prop) float32
        },
        "action": Tensor,            # (T_w, frameskip, action_dim) float32
        "progress": Tensor,          # (T_w,) float32 in [0, 1]
        "step_indices": Tensor,      # (T_w,) int64 raw env step indices
        "prompt": str,
        "source": str,               # dataset plugin name, e.g. "libero"
        "subset": str,               # logical subset/suite, e.g. "libero_90"
        "task": str,
        "episode": str,              # episode identifier, e.g. "demo_0"
    }

Visual token scale parity
-------------------------
When ``use_cache=True``, ``obs["visual"]`` returns **raw** SmolVLM-256M
projector tokens (the exact same raw scale that ``SmolVLM.encode_images``
produces when ``use_cache=False``). Models use ``stats.normalize_vlm_tokens``
for ``D_vis`` MSE targets and ``stats.unnormalize_vlm_tokens`` before feeding
``D_vis(K)`` into frozen SmolVLM.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from omegaconf import OmegaConf
import torch
from torch.utils.data import Dataset

from keeper.data.base import (
    EpisodeMeta,
    EpisodeSource,
    cache_file_for_episode,
    concat_proprio,
    derive_split_seed,
    detect_noop_steps,
)
from keeper.data.config import (
    BaseDataConfig,
    ENV_CACHE_DIR,
    MixtureDataConfig,
    MixtureSourceEntry,
    resolve_data_path,
)
from keeper.data.stats import (
    DatasetStats,
    compute_mixture_action_proprio_stats,
    compute_vlm_token_stats,
)
from keeper.registry import build_data_source


@dataclass(frozen=True)
class _IndexedEpisode:
    """Internal window-indexing wrapper pairing ``EpisodeMeta`` with optional no-op indices."""

    meta: EpisodeMeta                                             # portable episode identity, length, and prompt
    cache_path: Path | None                                       # cached tokens HDF5 file when use_cache=True
    kept_indices: np.ndarray | None                               # sorted kept raw env indices if filter_noops=True else None

    @property
    def eff_len(self) -> int:
        """Number of usable steps in this episode (after optional no-op filtering)."""
        return self.meta.length if self.kept_indices is None else int(self.kept_indices.shape[0])  # raw length or filtered step count


class WindowDataset(Dataset):
    """Dataset-agnostic sliding-window PyTorch ``Dataset`` over any ``EpisodeSource`` or token cache.

    Args:
        source: concrete ``EpisodeSource`` implementation (loaded via
            ``keeper.registry.build_data_source``).
        episodes: ordered list of ``EpisodeMeta`` records belonging to this
            split.
        cfg: ``BaseDataConfig`` (typically ``source.cfg``) supplying windowing,
            camera, proprioception, cache, and no-op settings.
        num_frames: number of chunk-spaced observations per training window.
        stats: optional ``DatasetStats`` used to quantile-normalize actions and
            z-score proprioception. When ``None`` and ``cfg.use_cache=True``,
            loads ``<cache>/stats.json`` automatically if present.
    """

    def __init__(
        self,
        source: EpisodeSource,
        episodes: Sequence[EpisodeMeta],
        cfg: BaseDataConfig,
        *,
        num_frames: int,
        stats: DatasetStats | None = None,
    ):
        """Index episodes, verify any token cache upfront, and build the sliding-window index."""
        if num_frames < 1:                                        # window must include at least one observation frame
            raise ValueError(f"num_frames must be >= 1; got {num_frames}")
        if not episodes:                                          # guard empty split before indexing
            raise ValueError("WindowDataset requires at least one episode")

        # Store source/config references and resolve the optional visual token cache directory.
        self.source = source                                      # concrete EpisodeSource plugin
        self.cfg = cfg                                            # resolved BaseDataConfig for this split
        self.num_frames = int(num_frames)                         # T_w: chunk-spaced observation frames per window
        self.cache_dir = resolve_data_path(cfg.cache, ENV_CACHE_DIR, "data/cache/smolvlm256m") if cfg.use_cache else None  # active cache root or None for raw RGB

        # Auto-load portable stats.json from the cache folder if the caller did not pass explicit stats.
        if stats is None and self.cache_dir is not None and (self.cache_dir / "stats.json").is_file():
            stats = DatasetStats.load(self.cache_dir / "stats.json")  # load train-fit normalization stats alongside cached tokens
        self.stats = stats                                        # DatasetStats or None (raw unnormalized units)

        # Per-worker HDF5 cache handle dictionary (populated lazily in __getitem__, cleared on pickle).
        self._cache_handles: dict[Path, h5py.File] = {}           # cache_path -> open read-only h5py.File

        # Index episode metadata/no-op masks and fail fast if any cached token file is missing or incompatible.
        self.episodes: list[_IndexedEpisode] = self._index_episodes(episodes)
        if self.cache_dir is not None:                            # validate cache stride, attrs, episodes, and cameras upfront
            self._verify_cache()

        # Infer concatenated proprio width from first episode once (cheap metadata check).
        sample_proprio = self.source.read_proprio(self.episodes[0].meta, self.cfg.proprio_keys, np.array([0], dtype=np.int64))  # step-0 probe
        self.proprio_dim = int(concat_proprio(sample_proprio, self.cfg.proprio_keys).shape[-1])  # total concatenated d_prop width
        self.action_dim = int(cfg.action_dim)                     # per-step raw env action width
        self.num_cameras = int(cfg.num_cameras)                   # number of camera views per observation
        self.frameskip = int(cfg.frameskip)                       # env steps per action chunk / observation interval

        # Build compact flat list of (episode_idx, start_pos) pairs for O(1) DataLoader indexing.
        self.span = self.num_frames * cfg.frameskip               # total effective env steps covered by one window (incl. trailing chunk)
        start_step = cfg.cache_stride if cfg.use_cache else 1     # align starts to cached frame stride so every obs lands on a cached frame
        windows: list[tuple[int, int]] = []                       # flat table of valid (ep_idx, start_pos) pairs
        for ep_idx, ep in enumerate(self.episodes):
            if ep.eff_len < self.span:                            # skip episodes shorter than one full window
                continue
            for start in range(0, ep.eff_len - self.span + 1, start_step):  # enumerate every valid starting step
                windows.append((ep_idx, start))
        if not windows:                                           # fail loudly if every episode was shorter than span
            raise ValueError(f"no valid windows of span {self.span} ({self.num_frames} frames x frameskip={cfg.frameskip}) "
                             f"found across {len(self.episodes)} episodes")
        self.windows = windows                                    # immutable-by-convention flat window index

    def _index_episodes(self, episodes: Sequence[EpisodeMeta]) -> list[_IndexedEpisode]:
        """Compute optional no-op masks and cache file paths without loading RGB frames."""
        indexed: list[_IndexedEpisode] = []                       # output list matching input episode order
        for meta in episodes:
            cache_path = cache_file_for_episode(self.cache_dir, meta) if self.cache_dir is not None else None  # portable task HDF5 path
            kept: np.ndarray | None = None                        # None means all raw steps 0..T-1 are kept
            if self.cfg.filter_noops:                             # optionally drop stationary teleop no-op frames before windowing
                actions = self.source.read_actions(meta)          # (T, action_dim) float32 raw actions
                keep_mask = ~detect_noop_steps(actions, eps=self.cfg.noop_eps)  # (T,) bool: True for active steps
                kept = np.nonzero(keep_mask)[0].astype(np.int64)  # (T_eff,) int64 sorted raw env step indices
            indexed.append(_IndexedEpisode(meta=meta, cache_path=cache_path, kept_indices=kept))
        return indexed

    def _verify_cache(self) -> None:
        """Verify every indexed episode has a readable cached token file with matching stride, attrs, and cameras."""
        # Group episodes by task cache path so each HDF5 file is opened and audited only once.
        expected_attrs = self.source.cache_attrs() if hasattr(self.source, "cache_attrs") else {}  # source-specific attrs (e.g. flip_vertical)
        by_file: dict[Path, list[_IndexedEpisode]] = {}           # cache_path -> episodes expected inside that file
        for ep in self.episodes:
            assert ep.cache_path is not None
            by_file.setdefault(ep.cache_path, []).append(ep)

        # Check existence, file-level attributes, episode presence, camera keys, and frame counts.
        for cache_path, ep_list in by_file.items():
            if not cache_path.is_file():                          # tell the user the exact CLI command to generate the missing cache
                sample = ep_list[0].meta
                raise FileNotFoundError(
                    f"missing SmolVLM token cache {cache_path}; "
                    f"build it with `uv run python -m keeper.data.cache --dataset {sample.source} "
                    f"--subsets {sample.subset} --out {self.cache_dir}`"
                )
            with h5py.File(cache_path, "r") as cf:                # audit HDF5 header and shapes read-only
                cached_stride = int(cf.attrs.get("cache_stride", -1))  # -1 sentinel if attribute is missing
                if cached_stride != self.cfg.cache_stride:        # stride mismatch would index wrong timestamps
                    raise ValueError(f"{cache_path}: cache_stride is {cached_stride}, config expects {self.cfg.cache_stride}")
                for attr_k, attr_v in expected_attrs.items():     # verify source-specific attrs (e.g. orientation flags) match
                    if attr_k not in cf.attrs:                    # skip optional attrs not written by older caches
                        continue
                    cached_v = bool(cf.attrs[attr_k]) if isinstance(attr_v, bool) else cf.attrs[attr_k]  # normalize NumPy bool_ -> Python bool
                    if cached_v != attr_v:                        # fail loudly if cache was built with incompatible preprocessing
                        raise ValueError(f"{cache_path}: cached {attr_k}={cf.attrs[attr_k]!r}, config expects {attr_v!r}")
                if "data" not in cf:                              # verify standard top-level group exists
                    raise KeyError(f"{cache_path}: missing top-level 'data' group")
                data_grp = cf["data"]                             # per-episode HDF5 group container
                for ep in ep_list:
                    eid = ep.meta.episode_id                      # episode key inside data/
                    if eid not in data_grp:                       # fail loudly if episode was not cached
                        raise KeyError(f"{cache_path}: missing cached episode {eid!r}")
                    dgrp = data_grp[eid]                          # HDF5 group containing <cam>_tokens datasets
                    expected_frames = (ep.meta.length + self.cfg.cache_stride - 1) // self.cfg.cache_stride  # ceil(T / cache_stride)
                    for cam in self.cfg.cameras:
                        key = f"{cam}_tokens"                     # per-camera token dataset key
                        if key not in dgrp:                       # verify every configured camera is present
                            raise KeyError(f"{cache_path}/{eid}: missing {key!r}")
                        if dgrp[key].shape[0] < expected_frames:  # guard truncated or mismatched episode caches
                            raise ValueError(f"{cache_path}/{eid}/{key}: has {dgrp[key].shape[0]} frames, expected >= {expected_frames}")

    def _open_cache(self, path: Path) -> h5py.File:
        """Return a per-worker cached read-only ``h5py.File`` handle for cached token file ``path``."""
        handle = self._cache_handles.get(path)                    # look up existing handle for this worker process
        if handle is None or not handle.id.valid:                 # open lazily on first touch or if previously closed
            handle = h5py.File(path, "r")                         # read-only HDF5 handle kept open per worker
            self._cache_handles[path] = handle
        return handle

    def close(self) -> None:
        """Close open cache HDF5 handles and any open handles inside ``self.source``."""
        for h in self._cache_handles.values():                    # release every cached HDF5 file descriptor
            if h.id.valid:                                        # avoid closing an already-closed handle
                h.close()
        self._cache_handles.clear()                               # drop stale references so handles can reopen if needed
        self.source.close()                                       # also close raw dataset handles held by the source plugin

    def __getstate__(self) -> dict[str, Any]:
        """Drop unpicklable cache HDF5 handles before spawning DataLoader workers."""
        state = self.__dict__.copy()                              # shallow copy so parent process's handles stay untouched
        state["_cache_handles"] = {}                              # each worker opens its own HDF5 handles lazily
        return state

    def __len__(self) -> int:
        """Total number of sliding windows across all indexed episodes."""
        return len(self.windows)                                  # number of (ep_idx, start_pos) entries

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Load one training window of ``num_frames`` observations and ``(num_frames, frameskip, action_dim)`` actions."""
        ep_idx, start = self.windows[index]                       # unpack episode index and starting effective step
        ep = self.episodes[ep_idx]                                # indexed episode metadata + optional no-op map
        meta = ep.meta                                            # portable EpisodeMeta
        fs = self.cfg.frameskip                                   # env steps per chunk

        # Map effective window positions -> strictly increasing raw env frame indices.
        eff_obs_pos = np.arange(start, start + self.num_frames * fs, fs, dtype=np.int64)   # (T_w,) chunk-spaced obs positions
        eff_act_pos = np.arange(start, start + self.num_frames * fs, 1, dtype=np.int64)    # (T_w * fs,) dense action positions
        if ep.kept_indices is None:                                                        # no-op filtering off: effective == raw
            raw_obs_idx = eff_obs_pos                                                      # (T_w,) int64 raw env steps
            raw_act_idx = eff_act_pos                                                      # (T_w * fs,) int64 raw env steps
        else:
            raw_obs_idx = ep.kept_indices[eff_obs_pos]                                     # (T_w,) int64 raw steps skipping no-ops
            raw_act_idx = ep.kept_indices[eff_act_pos]                                     # (T_w * fs,) int64 raw steps skipping no-ops

        # Read raw actions and concatenated proprioception, then apply train-fit normalization if available.
        raw_actions = self.source.read_actions(meta, raw_act_idx)                          # (T_w * fs, action_dim) float32 raw env actions
        if raw_actions.shape[-1] != self.cfg.action_dim:                                   # guard source/config action width mismatch
            raise ValueError(
                f"{meta.source}/{meta.subset}/{meta.task}/{meta.episode_id}: "
                f"expected action_dim={self.cfg.action_dim}, got {raw_actions.shape[-1]}"
            )

        proprio_parts = self.source.read_proprio(meta, self.cfg.proprio_keys, raw_obs_idx)  # {key: (T_w, d_k) float32} raw physical units
        proprio = concat_proprio(proprio_parts, self.cfg.proprio_keys)                      # (T_w, d_prop) float32 concatenated proprio

        if self.stats is not None:                                                         # convert raw dataset units -> model units
            raw_actions = self.stats.normalize_actions(raw_actions)                        # (T_w * fs, action_dim) quantile-normalized & clipped
            proprio = self.stats.normalize_proprio(proprio, self.cfg.proprio_keys)         # (T_w, d_prop) per-dimension z-scored

        actions_chunked = raw_actions.reshape(self.num_frames, fs, self.cfg.action_dim)    # (T_w, frameskip, action_dim) float32 action chunks

        # Read visual observations: either cached raw-scale SmolVLM tokens or raw upright RGB frames.
        if self.cfg.use_cache:
            assert ep.cache_path is not None
            cf = self._open_cache(ep.cache_path)                                           # per-worker read-only HDF5 handle
            dgrp = cf["data"][meta.episode_id]                                             # episode group holding <cam>_tokens
            cache_idx = raw_obs_idx // self.cfg.cache_stride                               # (T_w,) int64 indices into strided cache array
            cam_tokens = [np.asarray(dgrp[f"{cam}_tokens"][cache_idx], dtype=np.float32) for cam in self.cfg.cameras]  # list of (T_w, n_patches, d_vlm)
            visual_np = np.stack(cam_tokens, axis=1)                                       # (T_w, n_cam, n_patches, d_vlm) float32 raw projector scale
            visual = torch.from_numpy(visual_np)                                           # zero-copy float32 tensor
        else:
            rgb = self.source.read_rgb(meta, self.cfg.cameras, raw_obs_idx)                # (T_w, n_cam, H, W, 3) uint8 upright RGB
            visual_np = np.ascontiguousarray(np.transpose(rgb, (0, 1, 4, 2, 3)))           # (T_w, n_cam, 3, H, W) uint8 NCHW contiguous
            visual = torch.from_numpy(visual_np)                                           # zero-copy uint8 tensor

        # Compute fractional episode progress in [0, 1] at each sampled observation step.
        denom = float(max(ep.eff_len - 1, 1))                                              # avoid division by zero on 1-step episodes
        progress = torch.from_numpy((eff_obs_pos / denom).astype(np.float32))              # (T_w,) float32 in [0, 1]

        return {
            "obs": {
                "visual": visual,                                                          # (T_w, n_cam, 3, H, W) uint8 OR (T_w, n_cam, n_patches, d_vlm) fp32
                "proprio": torch.from_numpy(proprio),                                      # (T_w, d_prop) float32
            },
            "action": torch.from_numpy(actions_chunked),                                   # (T_w, frameskip, action_dim) float32
            "progress": progress,                                                          # (T_w,) float32 progress in [0, 1]
            "step_indices": torch.from_numpy(raw_obs_idx),                                 # (T_w,) int64 raw env step indices
            "episode_length": ep.eff_len,                                                  # effective episode length (after optional no-op drop)
            "success": float(meta.success),                                                # 1.0 for successful trajectory, 0.0 for failure
            "outcome": meta.outcome,                                                       # outcome tag: "demo" | "online_success" | "online_failure"
            "prompt": meta.prompt,                                                         # natural-language task instruction
            "source": meta.source,                                                         # dataset plugin name
            "subset": meta.subset,                                                         # logical subset/suite name
            "task": meta.task,                                                             # canonical task identifier
            "episode": meta.episode_id,                                                    # episode identifier within the task
        }


class MixtureWindowDataset(Dataset):
    """Weighted, stratified mixture over multiple ``WindowDataset`` instances.

    Each epoch (configured via ``set_epoch(epoch)``; epoch 0 initialized at
    construction) allocates exact stratified window counts proportional to
    ``weights`` across the child datasets and cycles random per-source
    permutations without replacement so smaller sources are upsampled evenly
    without dropping windows. Works directly with standard PyTorch
    ``DataLoader(shuffle=True, num_workers=...)``.
    """

    def __init__(
        self,
        datasets: Sequence[WindowDataset],
        weights: Sequence[float],
        *,
        epoch_size: int | None = None,
        seed: int = 0,
        stats: DatasetStats | None = None,
    ):
        """Validate component compatibility and build the epoch-0 sampling schedule."""
        if not datasets:                                          # mixture needs at least one child dataset
            raise ValueError("MixtureWindowDataset requires at least one child dataset")
        if len(datasets) != len(weights):                         # weights must match datasets 1-to-1
            raise ValueError(f"datasets ({len(datasets)}) and weights ({len(weights)}) must have the same length")
        if any(w <= 0.0 for w in weights):                        # every child must have strictly positive sampling weight
            raise ValueError(f"all mixture weights must be > 0; got {list(weights)}")

        # Ensure every child dataset emits tensors with identical batchable shapes.
        ref = datasets[0]                                         # reference dataset defining the canonical tensor shapes
        for idx, ds in enumerate(datasets[1:], start=1):
            for attr in ("action_dim", "proprio_dim", "num_cameras", "frameskip", "num_frames"):
                if getattr(ds, attr) != getattr(ref, attr):       # mismatched shapes would crash default PyTorch collation
                    raise ValueError(
                        f"mixture dataset[{idx}] has {attr}={getattr(ds, attr)}, "
                        f"expected {getattr(ref, attr)} to match dataset[0]"
                    )

        # Normalize mixture weights to probabilities and resolve the number of windows per epoch.
        self.datasets = list(datasets)                            # owned list of child WindowDatasets
        total_w = float(sum(weights))                             # positive denominator for weight normalization
        self.weights = [float(w) for w in weights]                # raw positive mixture weights
        self.probs = [w / total_w for w in self.weights]          # normalized target sampling probabilities summing to 1.0
        self.epoch_size = sum(len(d) for d in self.datasets) if epoch_size is None else int(epoch_size)  # total windows drawn per epoch
        if self.epoch_size < 1:                                   # guard zero/negative epoch_size overrides
            raise ValueError(f"epoch_size must be >= 1; got {self.epoch_size}")
        self.seed = int(seed)                                     # base seed for per-epoch BLAKE2b schedule RNG
        self.stats = stats                                        # shared DatasetStats (or None when per-child stats are used)

        # Mirror canonical shape attributes so train.py can inspect MixtureWindowDataset identically to WindowDataset.
        self.action_dim = ref.action_dim                          # per-step action width
        self.proprio_dim = ref.proprio_dim                        # concatenated proprio width
        self.num_cameras = ref.num_cameras                        # cameras per observation
        self.frameskip = ref.frameskip                            # env steps per action chunk
        self.num_frames = ref.num_frames                          # observation frames per window

        self.epoch = 0                                            # current schedule epoch index
        self._schedule = np.empty((0, 2), dtype=np.int64)         # (epoch_size, 2): [dataset_idx, local_window_idx]
        self.set_epoch(0)                                         # materialize epoch-0 schedule immediately so __getitem__ works right away

    def _allocate_counts(self) -> list[int]:
        """Convert normalized probabilities into exact integer counts summing to ``epoch_size``."""
        # Largest-remainder (Hamilton) apportionment keeps per-source counts within 1 of exact probabilities.
        raw = [p * self.epoch_size for p in self.probs]           # exact fractional target count per child dataset
        counts = [int(np.floor(x)) for x in raw]                  # integer floor allocation per child
        remainder = self.epoch_size - sum(counts)                 # leftover slots to distribute (0 <= remainder < len(datasets))
        if remainder > 0:
            order = sorted(range(len(raw)), key=lambda i: raw[i] - counts[i], reverse=True)  # rank by largest fractional remainder
            for i in order[:remainder]:                           # award +1 slot to the top-remainder datasets
                counts[i] += 1
        return counts                                             # exact integer counts summing to self.epoch_size

    def set_epoch(self, epoch: int) -> None:
        """Rebuild the deterministic stratified ``(dataset_idx, local_idx)`` schedule for ``epoch``."""
        self.epoch = int(epoch)                                   # record active epoch index
        rng = np.random.default_rng(derive_split_seed(self.seed, "mixture_epoch", self.epoch))  # deterministic per-epoch PRNG
        counts = self._allocate_counts()                          # exact number of windows drawn from each child this epoch

        # Draw each child's allocated indices by cycling full permutations, then interleave all children randomly.
        pairs: list[np.ndarray] = []                              # per-child (count_i, 2) arrays of [ds_idx, local_idx]
        for ds_idx, (ds, count) in enumerate(zip(self.datasets, counts, strict=True)):
            if count == 0:                                        # skip children allocated 0 windows (e.g. tiny epoch_size)
                continue
            n = len(ds)                                           # number of windows available in this child dataset
            # Cycle full random permutations so every window is visited evenly before repeating.
            chunks: list[np.ndarray] = []                         # concatenated slices of random permutations
            remaining = count                                     # windows still needed for this child
            while remaining > 0:
                perm = rng.permutation(n).astype(np.int64)        # (n,) full permutation without replacement
                take = min(remaining, n)                          # take full epoch or final partial slice
                chunks.append(perm[:take])                        # append local window indices
                remaining -= take
            local_ids = np.concatenate(chunks, axis=0)            # (count,) int64 local indices into ds
            ds_col = np.full((count,), ds_idx, dtype=np.int64)    # (count,) int64 constant child dataset index
            pairs.append(np.stack([ds_col, local_ids], axis=1))   # (count, 2) int64 [ds_idx, local_idx]

        schedule = np.concatenate(pairs, axis=0)                  # (epoch_size, 2) int64 grouped by child dataset
        self._schedule = schedule[rng.permutation(schedule.shape[0])]  # (epoch_size, 2) int64 globally shuffled across children

    def close(self) -> None:
        """Close all child ``WindowDataset`` instances."""
        for ds in self.datasets:                                  # release file handles in every child dataset and source
            ds.close()

    def __len__(self) -> int:
        """Number of sampled windows in one epoch of the mixture."""
        return int(self._schedule.shape[0])                       # equals self.epoch_size

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Fetch the scheduled window for ``index`` from its assigned child dataset."""
        ds_idx = int(self._schedule[index, 0])                    # which child WindowDataset owns this slot
        local_idx = int(self._schedule[index, 1])                 # window index inside that child dataset
        return self.datasets[ds_idx][local_idx]                   # delegate to child __getitem__ (same canonical dict contract)


def _cfg_name(cfg: Any) -> str:
    """Extract ``name`` from a dataclass or mapping config, raising ``KeyError`` if missing."""
    name = cfg.get("name", "") if isinstance(cfg, Mapping) else getattr(cfg, "name", "")  # support dict, DictConfig, or dataclass
    if not isinstance(name, str) or not name:                                             # fail loudly when component name is missing
        raise KeyError("data config must specify a non-empty string 'name'")
    return name


def _resolve_mixture_cfg(cfg: MixtureDataConfig | Mapping[str, Any]) -> MixtureDataConfig:
    """Validate a ``MixtureDataConfig`` or mapping against ``MixtureDataConfig``."""
    if isinstance(cfg, MixtureDataConfig):                        # fast path when already validated as MixtureDataConfig
        return cfg
    # Normalize raw mapping entries into MixtureSourceEntry instances, then validate against the Hydra schema.
    raw = dict(cfg)                                               # shallow copy so caller's mapping is never mutated
    if "train" in raw and raw["train"] is not None:
        entries = []                                              # coerced list of MixtureSourceEntry objects
        for item in raw["train"]:
            if isinstance(item, MixtureSourceEntry):              # already structured
                entries.append(item)
            elif isinstance(item, Mapping):                       # unpack raw dict/DictConfig (rejects unknown keys via dataclass __init__)
                entries.append(MixtureSourceEntry(**dict(item)))
            else:
                raise TypeError(f"mixture train entry must be MixtureSourceEntry or mapping; got {type(item).__name__}")
        raw["train"] = entries                                    # replace raw train entries with typed dataclasses
    resolved = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(MixtureDataConfig), raw))  # schema check rejects unknown keys
    assert isinstance(resolved, MixtureDataConfig)
    return resolved


def _all_caches_present(episodes: Sequence[EpisodeMeta], cache_root: Path) -> bool:
    """True if every cached token HDF5 referenced by ``episodes`` exists under ``cache_root``."""
    return bool(episodes) and all(cache_file_for_episode(cache_root, ep).is_file() for ep in episodes)  # require non-empty and all files on disk


def compute_train_stats(
    cfg: BaseDataConfig | MixtureDataConfig | Mapping[str, Any],
    *,
    include_vlm: bool = True,
    out_path: str | Path | None = None,
) -> DatasetStats:
    """Compute ``DatasetStats`` strictly on the **training split(s)** of ``cfg`` (zero val leakage).

    Works identically for any single-source config or ``MixtureDataConfig``.
    When ``include_vlm=True`` and the configured source(s) have cached token
    files present on disk, also streams exact train-only ``(vlm_mean, vlm_std)``.
    """
    if _cfg_name(cfg) == "mixture":                               # multi-source mixture: aggregate train splits jointly
        mix_cfg = _resolve_mixture_cfg(cfg)                       # validate mixture config schema
        if not mix_cfg.train:                                     # mixture must declare at least one training source
            raise ValueError("MixtureDataConfig.train must contain at least one source entry")
        entries: list[tuple[EpisodeSource, list[EpisodeMeta]]] = []  # (source, train_episodes) pairs
        sources: list[EpisodeSource] = []                         # track opened sources so finally always closes them
        try:
            # Build every training source and gather only its training split (discarding val splits).
            for entry in mix_cfg.train:
                src = build_data_source(entry.source)             # load concrete EpisodeSource via registry
                sources.append(src)
                train_eps, _ = src.get_splits()                   # strictly training episodes (zero val leakage)
                entries.append((src, train_eps))
            stats = compute_mixture_action_proprio_stats(entries)  # exact joint action quantiles & per-field proprio stats
            if include_vlm and all(src.cfg.use_cache for src in sources):
                # Stream VLM stats across all train episodes when caches exist under each source's cache root.
                from keeper.data.stats import RunningChannelStats  # local import for parallel Chan merge across sources

                acc: RunningChannelStats | None = None            # combined float64 accumulator across all mixture sources
                for src, eps in entries:
                    cache_dir = resolve_data_path(src.cfg.cache, ENV_CACHE_DIR, "data/cache/smolvlm256m")  # resolve this source's cache dir
                    if not _all_caches_present(eps, cache_dir):   # abort VLM stats if any source lacks cached tokens
                        acc = None
                        break
                    mean_i, std_i, n_i = compute_vlm_token_stats(eps, cache_dir, cameras=src.cfg.cameras)  # train-only stats for this source
                    # Fold per-source stats directly via exact parallel Chan merge.
                    if acc is None:                               # seed accumulator from the first source
                        acc = RunningChannelStats(mean_i.shape[0])
                        acc.count = n_i
                        acc.mean = mean_i.astype(np.float64)      # (d_vlm,) float64
                        acc.m2 = (std_i.astype(np.float64) ** 2) * n_i  # recover sum of squared deviations M2 = var * N
                    else:
                        n_a, n_b = acc.count, n_i                 # existing vs. incoming token counts
                        n_tot = n_a + n_b                         # merged total token count
                        m_b = mean_i.astype(np.float64)           # (d_vlm,) float64 incoming mean
                        m2_b = (std_i.astype(np.float64) ** 2) * n_b  # (d_vlm,) float64 incoming M2
                        delta = m_b - acc.mean                    # (d_vlm,) float64 mean shift between populations
                        acc.mean = acc.mean + delta * (n_b / n_tot)  # exact weighted mean merge
                        acc.m2 = acc.m2 + m2_b + (delta ** 2) * (n_a * n_b / n_tot)  # Chan's parallel M2 merge
                        acc.count = n_tot                         # commit merged count
                if acc is not None:                               # attach merged VLM stats only when every source had caches
                    vlm_mean, vlm_std = acc.finalize()            # ((d_vlm,), (d_vlm,)) float32
                    stats.vlm_mean = vlm_mean
                    stats.vlm_std = vlm_std
                    stats.n_vlm_tokens = acc.count
        finally:
            for src in sources:                                   # always release HDF5 handles even on error
                src.close()
    else:                                                         # single-source config path
        src = build_data_source(cfg)                              # load concrete EpisodeSource plugin via registry
        try:
            train_eps, _ = src.get_splits()                       # strictly training episodes (zero val leakage)
            stats = compute_mixture_action_proprio_stats([(src, train_eps)])  # exact action quantiles & proprio stats
            if include_vlm and src.cfg.use_cache:                 # optionally stream VLM token stats when cache is enabled
                cache_dir = resolve_data_path(src.cfg.cache, ENV_CACHE_DIR, "data/cache/smolvlm256m")  # resolve cache directory
                if _all_caches_present(train_eps, cache_dir):     # compute only if every train episode is already cached
                    vlm_mean, vlm_std, n_tok = compute_vlm_token_stats(train_eps, cache_dir, cameras=src.cfg.cameras)
                    stats.vlm_mean = vlm_mean
                    stats.vlm_std = vlm_std
                    stats.n_vlm_tokens = n_tok
        finally:
            src.close()                                           # always close source handles

    if out_path is not None:                                      # optionally persist portable JSON stats to disk
        stats.save(out_path)
    return stats


def build_datasets(
    cfg: BaseDataConfig | MixtureDataConfig | Mapping[str, Any],
    *,
    num_frames: int,
    stats: DatasetStats | None = None,
) -> tuple[WindowDataset | MixtureWindowDataset, dict[str, WindowDataset]]:
    """Build ``(train_dataset, named_val_datasets)`` from any single-source or mixture config.

    - Single source (e.g. ``LiberoDataConfig`` or any plugin under
      ``keeper/data/sources/<name>/``): returns ``(WindowDataset,
      {split_name: WindowDataset})`` where ``val_datasets`` contains
      ``"train_heldout"`` (when ``val_fraction > 0``) plus one named entry per
      held-out validation subset (e.g. ``"libero_10"``).
    - Mixture (``MixtureDataConfig``, ``name="mixture"``): returns
      ``(MixtureWindowDataset, {val_name: WindowDataset})`` after verifying
      that every training and validation source shares identical
      ``(action_dim, proprio_dim, num_cameras, frameskip)``.
    """
    # Single-source fast path: build train WindowDataset first so val splits inherit its exact active_stats.
    if _cfg_name(cfg) != "mixture":
        source = build_data_source(cfg)                           # instantiate concrete EpisodeSource via registry
        train_eps, val_splits = source.get_splits()               # deterministic train split + named held-out val splits
        train_ds = WindowDataset(source, train_eps, source.cfg, num_frames=num_frames, stats=stats)  # may auto-load cache stats.json
        active_stats = train_ds.stats                             # reuse train stats (including auto-loaded cache stats)
        val_datasets = {                                          # build one WindowDataset per named val split with train stats
            split_name: WindowDataset(source, eps, source.cfg, num_frames=num_frames, stats=active_stats)
            for split_name, eps in val_splits.items()
        }
        return train_ds, val_datasets

    # Multi-source mixture path: validate schema before opening any datasets.
    mix_cfg = _resolve_mixture_cfg(cfg)                           # validate MixtureDataConfig schema
    if not mix_cfg.train:                                         # mixture must contain at least one train entry
        raise ValueError("MixtureDataConfig.train must contain at least one source entry")

    # 1. Build all training sources and discover splits.
    train_sources: list[EpisodeSource] = []                       # instantiated train EpisodeSource plugins
    train_splits: list[tuple[EpisodeSource, list[EpisodeMeta], float]] = []  # (source, train_eps, sampling_weight)
    heldout_splits: list[tuple[str, EpisodeSource, list[EpisodeMeta]]] = []  # internal val splits harvested from train sources
    for idx, entry in enumerate(mix_cfg.train):
        src = build_data_source(entry.source)                     # build child EpisodeSource via registry
        train_sources.append(src)
        t_eps, v_map = src.get_splits()                           # separate train episodes from internal held-out val splits
        train_splits.append((src, t_eps, entry.weight))           # record source alongside its mixture weight
        for k, eps in v_map.items():                              # prefix val split labels when multiple train sources exist to avoid collisions
            label = f"{src.name}_{idx}_{k}" if len(mix_cfg.train) > 1 else k
            heldout_splits.append((label, src, eps))

    # 2. Resolve shared train-only stats when shared_stats=True and stats wasn't explicitly supplied.
    active_shared_stats = stats                                   # honor caller-supplied DatasetStats if provided
    if mix_cfg.shared_stats and active_shared_stats is None:      # compute joint train-only stats across all mixture train splits
        active_shared_stats = compute_train_stats(mix_cfg)

    # 3. Build child WindowDatasets and validate shape compatibility across train & val.
    child_datasets: list[WindowDataset] = []                      # one WindowDataset per training mixture entry
    child_weights: list[float] = []                               # parallel sampling weights
    for src, eps, weight in train_splits:
        ds_stats = active_shared_stats if mix_cfg.shared_stats else None  # shared stats or per-source cache stats.json
        child_datasets.append(WindowDataset(src, eps, src.cfg, num_frames=num_frames, stats=ds_stats))
        child_weights.append(weight)

    train_mix = MixtureWindowDataset(                             # validates identical shapes across all child datasets
        child_datasets,
        child_weights,
        epoch_size=mix_cfg.epoch_size,
        seed=mix_cfg.mix_seed,
        stats=active_shared_stats,
    )

    val_datasets: dict[str, WindowDataset] = {}                   # named validation datasets returned to train.py
    for label, src, eps in heldout_splits:                        # wrap internal held-out splits harvested from train sources
        ds_stats = active_shared_stats if mix_cfg.shared_stats else None
        val_datasets[label] = WindowDataset(src, eps, src.cfg, num_frames=num_frames, stats=ds_stats)

    # Build explicit mixture-level validation sources and verify their shapes match the training mixture.
    for val_name, val_src_cfg in mix_cfg.val.items():
        if val_name in val_datasets:                              # prevent silent overwrite of an internal held-out split name
            raise ValueError(f"duplicate validation split name {val_name!r} in MixtureDataConfig.val")
        v_src = build_data_source(val_src_cfg)                    # instantiate explicit validation EpisodeSource
        v_eps = v_src.discover_episodes()                         # use all discovered episodes in this dedicated val source
        v_stats = active_shared_stats if mix_cfg.shared_stats else None  # normalize with train stats (never fit on val)
        v_ds = WindowDataset(v_src, v_eps, v_src.cfg, num_frames=num_frames, stats=v_stats)
        for attr in ("action_dim", "proprio_dim", "num_cameras", "frameskip"):  # verify batch shape compatibility with train_mix
            if getattr(v_ds, attr) != getattr(train_mix, attr):
                raise ValueError(
                    f"mixture val split {val_name!r} has {attr}={getattr(v_ds, attr)}, "
                    f"expected {getattr(train_mix, attr)} to match training mixture"
                )
        val_datasets[val_name] = v_ds                             # register validated split

    return train_mix, val_datasets
