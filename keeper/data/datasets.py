"""PyTorch training/validation window datasets over LIBERO HDF5 demos and offline SmolVLM token caches.

Kept strictly free of ``keeper.models.*`` and ``keeper.encoders.*`` imports
(see AGENTS.md).

How a training window is cut (``frameskip = 4``, ``num_frames = 3``)::

    env step:   0 1 2 3 | 4 5 6 7 | 8 9 10 11
    frames:     ^         ^         ^           frames 0, 4, 8 (start = 0)
    actions:    a0..a3    a4..a7    a8..a11     (3, 4, 7) chunked actions

- ``action[i]`` (shape ``(frameskip, 7)``) is the chunk of ``frameskip`` env
  actions that follows observation ``i`` and transitions frame ``i`` to frame
  ``i + 1``. The trailing chunk at frame ``num_frames - 1`` is included so both
  Stage-1 world-model training (using ``action[:-1]``) and Stage-2 policy
  training (supervising ``pi`` on every frame) share the exact same loader.
- When ``cache_stride == 1`` (default), windows may start on **any** env frame
  ``0, 1, 2, ..., T - span``. When ``use_cache=True`` and ``cache_stride > 1``,
  window starts step by ``cache_stride`` so every sampled observation lands on
  a cached frame index.

Visual token scale parity
-------------------------
When ``use_cache=True``, ``obs["visual"]`` returns **raw** SmolVLM-256M
projector tokens ``(num_frames, n_cam, 64, 576)`` (the exact same raw scale
that ``SmolVLM.encode_images`` produces when ``use_cache=False``). Models use
``stats.normalize_vlm_tokens`` for ``D_vis`` MSE targets and
``stats.unnormalize_vlm_tokens`` before feeding ``D_vis(K)`` into frozen
SmolVLM.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import Dataset

from keeper.data.config import (
    CAMERA_HDF5_KEYS,
    ENV_CACHE_DIR,
    ENV_DATA_ROOT,
    LiberoDataConfig,
    resolve_data_path,
)
from keeper.data.libero import (
    TaskFileInfo,
    concat_proprio,
    detect_noop_steps,
    discover_task_files,
    list_demo_keys,
    orient_libero_frame,
)
from keeper.data.stats import LiberoStats


@dataclass(frozen=True)
class _EpisodeEntry:
    """Compact metadata for one episode (HDF5 file handles are opened lazily per worker)."""

    suite: str
    task: str
    demo: str
    prompt: str
    hdf5_path: Path                                               # source LIBERO HDF5 file
    cache_path: Path | None                                       # cached tokens HDF5 file when use_cache=True
    raw_len: int                                                  # original episode length before optional no-op filter
    kept_indices: np.ndarray | None                               # sorted kept env indices if filter_noops=True else None

    @property
    def eff_len(self) -> int:
        """Number of usable steps in this episode (after optional no-op filtering)."""
        return self.raw_len if self.kept_indices is None else int(self.kept_indices.shape[0])


def cache_file_for_task(cache_root: Path, suite: str, task: str) -> Path:
    """Portable per-task cache file path: ``<cache_root>/<suite>/<task>_tokens.h5``."""
    return cache_root / suite / f"{task}_tokens.h5"


def _resolve_split_demos(demos: list[str], split: str, val_fraction: float, use_suite_split: bool) -> list[str]:
    """Select the train or val subset of demo keys for one task."""
    if use_suite_split or val_fraction == 0.0:
        return demos
    n = len(demos)
    n_val = max(1, int(round(n * val_fraction))) if n >= 2 else 0
    if split == "train":
        return demos[: n - n_val]
    return demos[n - n_val :]


class LiberoWindowDataset(Dataset):
    """Sliding-window PyTorch ``Dataset`` over LIBERO HDF5 trajectories or cached SmolVLM tokens.

    Args:
        cfg: ``LiberoDataConfig`` or mapping validated against ``LiberoDataConfig``.
        num_frames: number of chunk-spaced observations per training window.
        split: ``"train"`` or ``"val"``. When ``cfg.val_suites`` is non-empty,
            ``"train"`` loads ``cfg.suites`` and ``"val"`` loads
            ``cfg.val_suites``. When ``cfg.val_suites`` is empty, both splits
            read ``cfg.suites`` and partition demos per task via
            ``cfg.val_fraction``.
        stats: optional ``LiberoStats`` used to quantile-normalize actions and
            z-score proprioception. When ``None`` and ``cfg.use_cache=True``,
            loads ``<cache>/stats.json`` automatically if present.
    """

    def __init__(
        self,
        cfg: LiberoDataConfig | Mapping[str, Any],
        *,
        num_frames: int,
        split: str = "train",
        stats: LiberoStats | None = None,
    ):
        """Index episodes, verify any token cache upfront, and build the window index."""
        if not isinstance(cfg, LiberoDataConfig):
            cfg = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(LiberoDataConfig), dict(cfg)))
        if num_frames < 1:
            raise ValueError(f"num_frames must be >= 1; got {num_frames}")
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val'; got {split!r}")

        self.cfg = cfg
        self.num_frames = int(num_frames)
        self.split = split
        self.root = resolve_data_path(cfg.root, ENV_DATA_ROOT, "data/libero")
        self.cache_dir = resolve_data_path(cfg.cache, ENV_CACHE_DIR, "data/cache/smolvlm256m") if cfg.use_cache else None

        use_suite_split = len(cfg.val_suites) > 0
        if split == "val" and not use_suite_split and cfg.val_fraction == 0.0:
            raise ValueError("split='val' requires either non-empty data.val_suites or data.val_fraction > 0")
        active_suites = cfg.val_suites if (split == "val" and use_suite_split) else cfg.suites

        if stats is None and self.cache_dir is not None and (self.cache_dir / "stats.json").is_file():
            stats = LiberoStats.load(self.cache_dir / "stats.json")
        self.stats = stats

        # Per-worker HDF5 file handle cache (populated lazily in __getitem__, cleared on pickle).
        self._handles: dict[Path, h5py.File] = {}

        task_files = discover_task_files(self.root, active_suites, max_tasks=cfg.max_tasks)
        self.episodes: list[_EpisodeEntry] = self._index_episodes(task_files, use_suite_split=use_suite_split)
        if self.cache_dir is not None:
            self._verify_cache()

        # Build flat list of (episode_idx, start_pos) pairs.
        self.span = self.num_frames * cfg.frameskip                       # total effective env steps covered by one window
        start_step = cfg.cache_stride if cfg.use_cache else 1             # 1 when cache_stride=1 -> every start frame
        windows: list[tuple[int, int]] = []
        for ep_idx, ep in enumerate(self.episodes):
            if ep.eff_len < self.span:
                continue                                                  # skip episodes shorter than one full window
            for start in range(0, ep.eff_len - self.span + 1, start_step):
                windows.append((ep_idx, start))
        if not windows:
            raise ValueError(f"no valid windows of span {self.span} ({self.num_frames} frames x frameskip={cfg.frameskip}) "
                             f"found in split={split!r} across {len(self.episodes)} episodes")
        self.windows = windows

    def _index_episodes(self, task_files: list[TaskFileInfo], *, use_suite_split: bool) -> list[_EpisodeEntry]:
        """Scan HDF5 demo lengths (and optional no-op masks) without loading RGB frames."""
        entries: list[_EpisodeEntry] = []
        for info in task_files:
            cache_path = cache_file_for_task(self.cache_dir, info.suite, info.task) if self.cache_dir is not None else None
            with h5py.File(info.path, "r") as f:
                demos = list_demo_keys(f)
                if self.cfg.max_demos_per_task is not None:
                    demos = demos[: self.cfg.max_demos_per_task]
                demos = _resolve_split_demos(demos, self.split, self.cfg.val_fraction, use_suite_split)
                for dk in demos:
                    grp = f["data"][dk]
                    actions = np.asarray(grp["actions"][()], dtype=np.float32)
                    raw_len = int(actions.shape[0])
                    kept: np.ndarray | None = None
                    if self.cfg.filter_noops:
                        keep_mask = ~detect_noop_steps(actions, eps=self.cfg.noop_eps)
                        kept = np.nonzero(keep_mask)[0].astype(np.int64)
                    entries.append(_EpisodeEntry(
                        suite=info.suite,
                        task=info.task,
                        demo=dk,
                        prompt=info.prompt,
                        hdf5_path=info.path,
                        cache_path=cache_path,
                        raw_len=raw_len,
                        kept_indices=kept,
                    ))
        return entries

    def _verify_cache(self) -> None:
        """Verify every indexed episode has a readable cached token file with matching stride and cameras."""
        checked: set[Path] = set()
        for ep in self.episodes:
            assert ep.cache_path is not None
            if not ep.cache_path.is_file():
                raise FileNotFoundError(
                    f"missing SmolVLM token cache {ep.cache_path}; "
                    f"build it with `uv run python -m keeper.data.cache --root {self.root} --out {self.cache_dir} --suites {ep.suite}`"
                )
            with h5py.File(ep.cache_path, "r") as cf:
                if ep.cache_path not in checked:
                    cached_stride = int(cf.attrs.get("cache_stride", -1))
                    if cached_stride != self.cfg.cache_stride:
                        raise ValueError(f"{ep.cache_path}: cache_stride is {cached_stride}, config expects {self.cfg.cache_stride}")
                    checked.add(ep.cache_path)
                if "data" not in cf or ep.demo not in cf["data"]:
                    raise KeyError(f"{ep.cache_path}: missing cached demo {ep.demo!r}")
                dgrp = cf["data"][ep.demo]
                expected_frames = (ep.raw_len + self.cfg.cache_stride - 1) // self.cfg.cache_stride
                for cam in self.cfg.cameras:
                    key = f"{cam}_tokens"
                    if key not in dgrp:
                        raise KeyError(f"{ep.cache_path}/{ep.demo}: missing {key!r}")
                    if dgrp[key].shape[0] < expected_frames:
                        raise ValueError(f"{ep.cache_path}/{ep.demo}/{key}: has {dgrp[key].shape[0]} frames, expected >= {expected_frames}")

    def _open(self, path: Path) -> h5py.File:
        """Return a per-worker cached read-only ``h5py.File`` handle for ``path``."""
        handle = self._handles.get(path)
        if handle is None or not handle.id.valid:
            handle = h5py.File(path, "r")
            self._handles[path] = handle
        return handle

    def close(self) -> None:
        """Close any open HDF5 file handles held by this worker."""
        for h in self._handles.values():
            if h.id.valid:
                h.close()
        self._handles.clear()

    def __getstate__(self) -> dict[str, Any]:
        """Drop unpicklable HDF5 handles before spawning DataLoader workers."""
        state = self.__dict__.copy()
        state["_handles"] = {}
        return state

    def __len__(self) -> int:
        """Total number of sliding windows across all indexed episodes."""
        return len(self.windows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Load one training window of ``num_frames`` observations and ``(num_frames, frameskip, 7)`` actions."""
        ep_idx, start = self.windows[index]
        ep = self.episodes[ep_idx]
        fs = self.cfg.frameskip

        # Map effective window positions -> raw env frame indices inside the HDF5 file.
        eff_obs_pos = np.arange(start, start + self.num_frames * fs, fs, dtype=np.int64)   # (T_w,)
        eff_act_pos = np.arange(start, start + self.num_frames * fs, 1, dtype=np.int64)    # (T_w * fs,)
        if ep.kept_indices is None:
            raw_obs_idx = eff_obs_pos
            raw_act_idx = eff_act_pos
        else:
            raw_obs_idx = ep.kept_indices[eff_obs_pos]
            raw_act_idx = ep.kept_indices[eff_act_pos]

        # Read actions and requested proprioception from the source LIBERO HDF5.
        src = self._open(ep.hdf5_path)
        grp = src["data"][ep.demo]
        obs_grp = grp["obs"]

        # h5py fancy indexing requires strictly increasing indices (guaranteed by arange / kept_indices).
        raw_actions = np.asarray(grp["actions"][raw_act_idx], dtype=np.float32)            # (T_w * fs, 7)
        if raw_actions.shape[-1] != self.cfg.action_dim:
            raise ValueError(f"{ep.hdf5_path}/{ep.demo}: expected action_dim={self.cfg.action_dim}, got {raw_actions.shape[-1]}")

        proprio_parts = {}
        for k in self.cfg.proprio_keys:
            if k not in obs_grp:
                raise KeyError(f"{ep.hdf5_path}/{ep.demo}: missing proprio key {k!r}; available: {sorted(obs_grp.keys())}")
            arr = np.asarray(obs_grp[k][raw_obs_idx], dtype=np.float32)
            proprio_parts[k] = arr[:, None] if arr.ndim == 1 else arr
        proprio = concat_proprio(proprio_parts, self.cfg.proprio_keys)                     # (T_w, d_prop)

        if self.stats is not None:
            raw_actions = self.stats.normalize_actions(raw_actions)
            proprio = self.stats.normalize_proprio(proprio, self.cfg.proprio_keys)

        actions_chunked = raw_actions.reshape(self.num_frames, fs, self.cfg.action_dim)    # (T_w, frameskip, 7)

        # Read visual observations: either cached SmolVLM tokens or raw upright RGB frames.
        if self.cfg.use_cache:
            assert ep.cache_path is not None
            cf = self._open(ep.cache_path)
            dgrp = cf["data"][ep.demo]
            cache_idx = raw_obs_idx // self.cfg.cache_stride
            cam_tokens = [np.asarray(dgrp[f"{cam}_tokens"][cache_idx], dtype=np.float32) for cam in self.cfg.cameras]
            visual_np = np.stack(cam_tokens, axis=1)                                       # (T_w, n_cam, 64, 576) float32 raw scale
            visual = torch.from_numpy(visual_np)
        else:
            cam_frames = []
            for cam in self.cfg.cameras:
                h5_key = CAMERA_HDF5_KEYS[cam]
                if h5_key not in obs_grp:
                    raise KeyError(f"{ep.hdf5_path}/{ep.demo}: missing camera {h5_key!r}")
                frames = np.asarray(obs_grp[h5_key][raw_obs_idx], dtype=np.uint8)          # (T_w, H, W, 3)
                frames = orient_libero_frame(frames, flip_vertical=self.cfg.flip_vertical)
                cam_frames.append(np.transpose(frames, (0, 3, 1, 2)))                      # (T_w, 3, H, W)
            visual_np = np.ascontiguousarray(np.stack(cam_frames, axis=1))                 # (T_w, n_cam, 3, H, W) uint8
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
            "prompt": ep.prompt,
            "suite": ep.suite,
            "task": ep.task,
            "demo": ep.demo,
        }
