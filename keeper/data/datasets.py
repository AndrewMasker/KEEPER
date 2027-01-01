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

    meta: EpisodeMeta
    cache_path: Path | None                                       # cached tokens HDF5 file when use_cache=True
    kept_indices: np.ndarray | None                               # sorted kept raw env indices if filter_noops=True else None

    @property
    def eff_len(self) -> int:
        """Number of usable steps in this episode (after optional no-op filtering)."""
        return self.meta.length if self.kept_indices is None else int(self.kept_indices.shape[0])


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
        if num_frames < 1:
            raise ValueError(f"num_frames must be >= 1; got {num_frames}")
        if not episodes:
            raise ValueError("WindowDataset requires at least one episode")

        self.source = source
        self.cfg = cfg
        self.num_frames = int(num_frames)
        self.cache_dir = resolve_data_path(cfg.cache, ENV_CACHE_DIR, "data/cache/smolvlm256m") if cfg.use_cache else None

        if stats is None and self.cache_dir is not None and (self.cache_dir / "stats.json").is_file():
            stats = DatasetStats.load(self.cache_dir / "stats.json")
        self.stats = stats

        # Per-worker HDF5 cache handle dictionary (populated lazily in __getitem__, cleared on pickle).
        self._cache_handles: dict[Path, h5py.File] = {}

        self.episodes: list[_IndexedEpisode] = self._index_episodes(episodes)
        if self.cache_dir is not None:
            self._verify_cache()

        # Infer concatenated proprio width from first episode once (cheap metadata check).
        sample_proprio = self.source.read_proprio(self.episodes[0].meta, self.cfg.proprio_keys, np.array([0], dtype=np.int64))
        self.proprio_dim = int(concat_proprio(sample_proprio, self.cfg.proprio_keys).shape[-1])
        self.action_dim = int(cfg.action_dim)
        self.num_cameras = int(cfg.num_cameras)
        self.frameskip = int(cfg.frameskip)

        # Build compact flat list of (episode_idx, start_pos) pairs.
        self.span = self.num_frames * cfg.frameskip               # total effective env steps covered by one window
        start_step = cfg.cache_stride if cfg.use_cache else 1     # 1 when cache_stride=1 -> every start frame
        windows: list[tuple[int, int]] = []
        for ep_idx, ep in enumerate(self.episodes):
            if ep.eff_len < self.span:
                continue                                          # skip episodes shorter than one full window
            for start in range(0, ep.eff_len - self.span + 1, start_step):
                windows.append((ep_idx, start))
        if not windows:
            raise ValueError(f"no valid windows of span {self.span} ({self.num_frames} frames x frameskip={cfg.frameskip}) "
                             f"found across {len(self.episodes)} episodes")
        self.windows = windows

    def _index_episodes(self, episodes: Sequence[EpisodeMeta]) -> list[_IndexedEpisode]:
        """Compute optional no-op masks and cache file paths without loading RGB frames."""
        indexed: list[_IndexedEpisode] = []
        for meta in episodes:
            cache_path = cache_file_for_episode(self.cache_dir, meta) if self.cache_dir is not None else None
            kept: np.ndarray | None = None
            if self.cfg.filter_noops:
                actions = self.source.read_actions(meta)
                keep_mask = ~detect_noop_steps(actions, eps=self.cfg.noop_eps)
                kept = np.nonzero(keep_mask)[0].astype(np.int64)
            indexed.append(_IndexedEpisode(meta=meta, cache_path=cache_path, kept_indices=kept))
        return indexed

    def _verify_cache(self) -> None:
        """Verify every indexed episode has a readable cached token file with matching stride, attrs, and cameras."""
        expected_attrs = self.source.cache_attrs() if hasattr(self.source, "cache_attrs") else {}
        by_file: dict[Path, list[_IndexedEpisode]] = {}
        for ep in self.episodes:
            assert ep.cache_path is not None
            by_file.setdefault(ep.cache_path, []).append(ep)

        for cache_path, ep_list in by_file.items():
            if not cache_path.is_file():
                sample = ep_list[0].meta
                raise FileNotFoundError(
                    f"missing SmolVLM token cache {cache_path}; "
                    f"build it with `uv run python -m keeper.data.cache --dataset {sample.source} "
                    f"--subsets {sample.subset} --out {self.cache_dir}`"
                )
            with h5py.File(cache_path, "r") as cf:
                cached_stride = int(cf.attrs.get("cache_stride", -1))
                if cached_stride != self.cfg.cache_stride:
                    raise ValueError(f"{cache_path}: cache_stride is {cached_stride}, config expects {self.cfg.cache_stride}")
                for attr_k, attr_v in expected_attrs.items():
                    if attr_k not in cf.attrs:
                        continue
                    cached_v = bool(cf.attrs[attr_k]) if isinstance(attr_v, bool) else cf.attrs[attr_k]
                    if cached_v != attr_v:
                        raise ValueError(f"{cache_path}: cached {attr_k}={cf.attrs[attr_k]!r}, config expects {attr_v!r}")
                if "data" not in cf:
                    raise KeyError(f"{cache_path}: missing top-level 'data' group")
                data_grp = cf["data"]
                for ep in ep_list:
                    eid = ep.meta.episode_id
                    if eid not in data_grp:
                        raise KeyError(f"{cache_path}: missing cached episode {eid!r}")
                    dgrp = data_grp[eid]
                    expected_frames = (ep.meta.length + self.cfg.cache_stride - 1) // self.cfg.cache_stride
                    for cam in self.cfg.cameras:
                        key = f"{cam}_tokens"
                        if key not in dgrp:
                            raise KeyError(f"{cache_path}/{eid}: missing {key!r}")
                        if dgrp[key].shape[0] < expected_frames:
                            raise ValueError(f"{cache_path}/{eid}/{key}: has {dgrp[key].shape[0]} frames, expected >= {expected_frames}")

    def _open_cache(self, path: Path) -> h5py.File:
        """Return a per-worker cached read-only ``h5py.File`` handle for cached token file ``path``."""
        handle = self._cache_handles.get(path)
        if handle is None or not handle.id.valid:
            handle = h5py.File(path, "r")
            self._cache_handles[path] = handle
        return handle

    def close(self) -> None:
        """Close open cache HDF5 handles and any open handles inside ``self.source``."""
        for h in self._cache_handles.values():
            if h.id.valid:
                h.close()
        self._cache_handles.clear()
        self.source.close()

    def __getstate__(self) -> dict[str, Any]:
        """Drop unpicklable cache HDF5 handles before spawning DataLoader workers."""
        state = self.__dict__.copy()
        state["_cache_handles"] = {}
        return state

    def __len__(self) -> int:
        """Total number of sliding windows across all indexed episodes."""
        return len(self.windows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Load one training window of ``num_frames`` observations and ``(num_frames, frameskip, action_dim)`` actions."""
        ep_idx, start = self.windows[index]
        ep = self.episodes[ep_idx]
        meta = ep.meta
        fs = self.cfg.frameskip

        # Map effective window positions -> strictly increasing raw env frame indices.
        eff_obs_pos = np.arange(start, start + self.num_frames * fs, fs, dtype=np.int64)   # (T_w,)
        eff_act_pos = np.arange(start, start + self.num_frames * fs, 1, dtype=np.int64)    # (T_w * fs,)
        if ep.kept_indices is None:
            raw_obs_idx = eff_obs_pos
            raw_act_idx = eff_act_pos
        else:
            raw_obs_idx = ep.kept_indices[eff_obs_pos]
            raw_act_idx = ep.kept_indices[eff_act_pos]

        raw_actions = self.source.read_actions(meta, raw_act_idx)                          # (T_w * fs, action_dim)
        if raw_actions.shape[-1] != self.cfg.action_dim:
            raise ValueError(
                f"{meta.source}/{meta.subset}/{meta.task}/{meta.episode_id}: "
                f"expected action_dim={self.cfg.action_dim}, got {raw_actions.shape[-1]}"
            )

        proprio_parts = self.source.read_proprio(meta, self.cfg.proprio_keys, raw_obs_idx)
        proprio = concat_proprio(proprio_parts, self.cfg.proprio_keys)                     # (T_w, d_prop)

        if self.stats is not None:
            raw_actions = self.stats.normalize_actions(raw_actions)
            proprio = self.stats.normalize_proprio(proprio, self.cfg.proprio_keys)

        actions_chunked = raw_actions.reshape(self.num_frames, fs, self.cfg.action_dim)    # (T_w, frameskip, action_dim)

        # Read visual observations: either cached raw-scale SmolVLM tokens or raw upright RGB frames.
        if self.cfg.use_cache:
            assert ep.cache_path is not None
            cf = self._open_cache(ep.cache_path)
            dgrp = cf["data"][meta.episode_id]
            cache_idx = raw_obs_idx // self.cfg.cache_stride
            cam_tokens = [np.asarray(dgrp[f"{cam}_tokens"][cache_idx], dtype=np.float32) for cam in self.cfg.cameras]
            visual_np = np.stack(cam_tokens, axis=1)                                       # (T_w, n_cam, n_patches, d_vlm) float32
            visual = torch.from_numpy(visual_np)
        else:
            rgb = self.source.read_rgb(meta, self.cfg.cameras, raw_obs_idx)                # (T_w, n_cam, H, W, 3) uint8 upright
            visual_np = np.ascontiguousarray(np.transpose(rgb, (0, 1, 4, 2, 3)))           # (T_w, n_cam, 3, H, W) uint8
            visual = torch.from_numpy(visual_np)

        denom = float(max(ep.eff_len - 1, 1))
        progress = torch.from_numpy((eff_obs_pos / denom).astype(np.float32))              # (T_w,) in [0, 1]

        return {
            "obs": {
                "visual": visual,
                "proprio": torch.from_numpy(proprio),
            },
            "action": torch.from_numpy(actions_chunked),
            "progress": progress,
            "step_indices": torch.from_numpy(raw_obs_idx),
            "episode_length": ep.eff_len,
            "success": float(meta.success),
            "outcome": meta.outcome,
            "prompt": meta.prompt,
            "source": meta.source,
            "subset": meta.subset,
            "task": meta.task,
            "episode": meta.episode_id,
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
        if not datasets:
            raise ValueError("MixtureWindowDataset requires at least one child dataset")
        if len(datasets) != len(weights):
            raise ValueError(f"datasets ({len(datasets)}) and weights ({len(weights)}) must have the same length")
        if any(w <= 0.0 for w in weights):
            raise ValueError(f"all mixture weights must be > 0; got {list(weights)}")

        ref = datasets[0]
        for idx, ds in enumerate(datasets[1:], start=1):
            for attr in ("action_dim", "proprio_dim", "num_cameras", "frameskip", "num_frames"):
                if getattr(ds, attr) != getattr(ref, attr):
                    raise ValueError(
                        f"mixture dataset[{idx}] has {attr}={getattr(ds, attr)}, "
                        f"expected {getattr(ref, attr)} to match dataset[0]"
                    )

        self.datasets = list(datasets)
        total_w = float(sum(weights))
        self.weights = [float(w) for w in weights]
        self.probs = [w / total_w for w in self.weights]
        self.epoch_size = sum(len(d) for d in self.datasets) if epoch_size is None else int(epoch_size)
        if self.epoch_size < 1:
            raise ValueError(f"epoch_size must be >= 1; got {self.epoch_size}")
        self.seed = int(seed)
        self.stats = stats

        self.action_dim = ref.action_dim
        self.proprio_dim = ref.proprio_dim
        self.num_cameras = ref.num_cameras
        self.frameskip = ref.frameskip
        self.num_frames = ref.num_frames

        self.epoch = 0
        self._schedule = np.empty((0, 2), dtype=np.int64)         # (epoch_size, 2): [dataset_idx, local_window_idx]
        self.set_epoch(0)

    def _allocate_counts(self) -> list[int]:
        """Convert normalized probabilities into exact integer counts summing to ``epoch_size``."""
        raw = [p * self.epoch_size for p in self.probs]
        counts = [int(np.floor(x)) for x in raw]
        remainder = self.epoch_size - sum(counts)
        if remainder > 0:
            order = sorted(range(len(raw)), key=lambda i: raw[i] - counts[i], reverse=True)
            for i in order[:remainder]:
                counts[i] += 1
        return counts

    def set_epoch(self, epoch: int) -> None:
        """Rebuild the deterministic stratified ``(dataset_idx, local_idx)`` schedule for ``epoch``."""
        self.epoch = int(epoch)
        rng = np.random.default_rng(derive_split_seed(self.seed, "mixture_epoch", self.epoch))
        counts = self._allocate_counts()

        pairs: list[np.ndarray] = []
        for ds_idx, (ds, count) in enumerate(zip(self.datasets, counts, strict=True)):
            if count == 0:
                continue
            n = len(ds)
            # Cycle full random permutations so every window is visited evenly before repeating.
            chunks: list[np.ndarray] = []
            remaining = count
            while remaining > 0:
                perm = rng.permutation(n).astype(np.int64)
                take = min(remaining, n)
                chunks.append(perm[:take])
                remaining -= take
            local_ids = np.concatenate(chunks, axis=0)
            ds_col = np.full((count,), ds_idx, dtype=np.int64)
            pairs.append(np.stack([ds_col, local_ids], axis=1))

        schedule = np.concatenate(pairs, axis=0)
        self._schedule = schedule[rng.permutation(schedule.shape[0])]

    def close(self) -> None:
        """Close all child ``WindowDataset`` instances."""
        for ds in self.datasets:
            ds.close()

    def __len__(self) -> int:
        """Number of sampled windows in one epoch of the mixture."""
        return int(self._schedule.shape[0])

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Fetch the scheduled window for ``index`` from its assigned child dataset."""
        ds_idx = int(self._schedule[index, 0])
        local_idx = int(self._schedule[index, 1])
        return self.datasets[ds_idx][local_idx]


def _cfg_name(cfg: Any) -> str:
    """Extract ``name`` from a dataclass or mapping config, raising ``KeyError`` if missing."""
    name = cfg.get("name", "") if isinstance(cfg, Mapping) else getattr(cfg, "name", "")
    if not isinstance(name, str) or not name:
        raise KeyError("data config must specify a non-empty string 'name'")
    return name


def _resolve_mixture_cfg(cfg: MixtureDataConfig | Mapping[str, Any]) -> MixtureDataConfig:
    """Validate a ``MixtureDataConfig`` or mapping against ``MixtureDataConfig``."""
    if isinstance(cfg, MixtureDataConfig):
        return cfg
    raw = dict(cfg)
    if "train" in raw and raw["train"] is not None:
        entries = []
        for item in raw["train"]:
            if isinstance(item, MixtureSourceEntry):
                entries.append(item)
            elif isinstance(item, Mapping):
                entries.append(MixtureSourceEntry(**dict(item)))
            else:
                raise TypeError(f"mixture train entry must be MixtureSourceEntry or mapping; got {type(item).__name__}")
        raw["train"] = entries
    resolved = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(MixtureDataConfig), raw))
    assert isinstance(resolved, MixtureDataConfig)
    return resolved


def _all_caches_present(episodes: Sequence[EpisodeMeta], cache_root: Path) -> bool:
    """True if every cached token HDF5 referenced by ``episodes`` exists under ``cache_root``."""
    return bool(episodes) and all(cache_file_for_episode(cache_root, ep).is_file() for ep in episodes)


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
    if _cfg_name(cfg) == "mixture":
        mix_cfg = _resolve_mixture_cfg(cfg)
        if not mix_cfg.train:
            raise ValueError("MixtureDataConfig.train must contain at least one source entry")
        entries: list[tuple[EpisodeSource, list[EpisodeMeta]]] = []
        sources: list[EpisodeSource] = []
        try:
            for entry in mix_cfg.train:
                src = build_data_source(entry.source)
                sources.append(src)
                train_eps, _ = src.get_splits()
                entries.append((src, train_eps))
            stats = compute_mixture_action_proprio_stats(entries)
            if include_vlm and all(src.cfg.use_cache for src in sources):
                # Stream VLM stats across all train episodes when caches exist under each source's cache root.
                from keeper.data.stats import RunningChannelStats

                acc: RunningChannelStats | None = None
                for src, eps in entries:
                    cache_dir = resolve_data_path(src.cfg.cache, ENV_CACHE_DIR, "data/cache/smolvlm256m")
                    if not _all_caches_present(eps, cache_dir):
                        acc = None
                        break
                    mean_i, std_i, n_i = compute_vlm_token_stats(eps, cache_dir, cameras=src.cfg.cameras)
                    # Fold per-source stats directly via exact parallel Chan merge.
                    if acc is None:
                        acc = RunningChannelStats(mean_i.shape[0])
                        acc.count = n_i
                        acc.mean = mean_i.astype(np.float64)
                        acc.m2 = (std_i.astype(np.float64) ** 2) * n_i
                    else:
                        n_a, n_b = acc.count, n_i
                        n_tot = n_a + n_b
                        m_b = mean_i.astype(np.float64)
                        m2_b = (std_i.astype(np.float64) ** 2) * n_b
                        delta = m_b - acc.mean
                        acc.mean = acc.mean + delta * (n_b / n_tot)
                        acc.m2 = acc.m2 + m2_b + (delta ** 2) * (n_a * n_b / n_tot)
                        acc.count = n_tot
                if acc is not None:
                    vlm_mean, vlm_std = acc.finalize()
                    stats.vlm_mean = vlm_mean
                    stats.vlm_std = vlm_std
                    stats.n_vlm_tokens = acc.count
        finally:
            for src in sources:
                src.close()
    else:
        src = build_data_source(cfg)
        try:
            train_eps, _ = src.get_splits()
            stats = compute_mixture_action_proprio_stats([(src, train_eps)])
            if include_vlm and src.cfg.use_cache:
                cache_dir = resolve_data_path(src.cfg.cache, ENV_CACHE_DIR, "data/cache/smolvlm256m")
                if _all_caches_present(train_eps, cache_dir):
                    vlm_mean, vlm_std, n_tok = compute_vlm_token_stats(train_eps, cache_dir, cameras=src.cfg.cameras)
                    stats.vlm_mean = vlm_mean
                    stats.vlm_std = vlm_std
                    stats.n_vlm_tokens = n_tok
        finally:
            src.close()

    if out_path is not None:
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
    if _cfg_name(cfg) != "mixture":
        source = build_data_source(cfg)
        train_eps, val_splits = source.get_splits()
        train_ds = WindowDataset(source, train_eps, source.cfg, num_frames=num_frames, stats=stats)
        active_stats = train_ds.stats                             # reuse train stats (including auto-loaded cache stats)
        val_datasets = {
            split_name: WindowDataset(source, eps, source.cfg, num_frames=num_frames, stats=active_stats)
            for split_name, eps in val_splits.items()
        }
        return train_ds, val_datasets

    mix_cfg = _resolve_mixture_cfg(cfg)
    if not mix_cfg.train:
        raise ValueError("MixtureDataConfig.train must contain at least one source entry")

    # 1. Build all training sources and discover splits.
    train_sources: list[EpisodeSource] = []
    train_splits: list[tuple[EpisodeSource, list[EpisodeMeta], float]] = []
    heldout_splits: list[tuple[str, EpisodeSource, list[EpisodeMeta]]] = []
    for idx, entry in enumerate(mix_cfg.train):
        src = build_data_source(entry.source)
        train_sources.append(src)
        t_eps, v_map = src.get_splits()
        train_splits.append((src, t_eps, entry.weight))
        for k, eps in v_map.items():
            label = f"{src.name}_{idx}_{k}" if len(mix_cfg.train) > 1 else k
            heldout_splits.append((label, src, eps))

    # 2. Resolve shared train-only stats when shared_stats=True and stats wasn't explicitly supplied.
    active_shared_stats = stats
    if mix_cfg.shared_stats and active_shared_stats is None:
        active_shared_stats = compute_train_stats(mix_cfg)

    # 3. Build child WindowDatasets and validate shape compatibility across train & val.
    child_datasets: list[WindowDataset] = []
    child_weights: list[float] = []
    for src, eps, weight in train_splits:
        ds_stats = active_shared_stats if mix_cfg.shared_stats else None
        child_datasets.append(WindowDataset(src, eps, src.cfg, num_frames=num_frames, stats=ds_stats))
        child_weights.append(weight)

    train_mix = MixtureWindowDataset(
        child_datasets,
        child_weights,
        epoch_size=mix_cfg.epoch_size,
        seed=mix_cfg.mix_seed,
        stats=active_shared_stats,
    )

    val_datasets: dict[str, WindowDataset] = {}
    for label, src, eps in heldout_splits:
        ds_stats = active_shared_stats if mix_cfg.shared_stats else None
        val_datasets[label] = WindowDataset(src, eps, src.cfg, num_frames=num_frames, stats=ds_stats)

    for val_name, val_src_cfg in mix_cfg.val.items():
        if val_name in val_datasets:
            raise ValueError(f"duplicate validation split name {val_name!r} in MixtureDataConfig.val")
        v_src = build_data_source(val_src_cfg)
        v_eps = v_src.discover_episodes()
        v_stats = active_shared_stats if mix_cfg.shared_stats else None
        v_ds = WindowDataset(v_src, v_eps, v_src.cfg, num_frames=num_frames, stats=v_stats)
        for attr in ("action_dim", "proprio_dim", "num_cameras", "frameskip"):
            if getattr(v_ds, attr) != getattr(train_mix, attr):
                raise ValueError(
                    f"mixture val split {val_name!r} has {attr}={getattr(v_ds, attr)}, "
                    f"expected {getattr(train_mix, attr)} to match training mixture"
                )
        val_datasets[val_name] = v_ds

    return train_mix, val_datasets
