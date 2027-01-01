"""Online rollout buffer ``EpisodeSource`` plugin and atomic HDF5 writer for Stage-3 training.

Stores collected online episodes under::

    <root>/<outcome>/<task>_rollouts.h5
      attrs["task"]          canonical task identifier
      attrs["prompt"]        natural-language instruction
      attrs["outcome"]       "online_success" | "online_failure"
      attrs["cameras"]       comma-separated camera names
      attrs["proprio_keys"]  comma-separated proprioception field names
      attrs["control_hz"]    env control rate in Hz
      data/ep_00000/
        attrs["success"]     bool (True / False)
        attrs["outcome"]     "online_success" | "online_failure"
        attrs["noise_level"] float exploration noise level
        attrs["prompt"]      exact instruction string
        actions              (T, action_dim) float32 raw env commands
        dones                (T,) bool
        rewards              (T,) float32
        obs/
          <cam>_rgb          (T, H, W, 3) uint8 upright, un-mirrored RGB
          <proprio_key>      (T, d_k) float32 raw physical proprio

Because ``RolloutSource`` implements the standard ``EpisodeSource`` protocol,
collected online episodes plug straight into ``keeper.data.cache``,
``WindowDataset``, ``MixtureWindowDataset``, and ``keeper.data.inspect``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from omegaconf import OmegaConf

from keeper.data.base import EpisodeData, EpisodeMeta, concat_proprio, split_episodes_by_task
from keeper.data.config import ENV_DATA_ROOT, resolve_data_path

from .config import RolloutDataConfig


def write_rollout_episode(
    root: str | Path,
    *,
    task: str,
    prompt: str,
    success: bool,
    actions: np.ndarray,
    rgb: Mapping[str, np.ndarray],
    proprio: Mapping[str, np.ndarray],
    dones: np.ndarray | None = None,
    rewards: np.ndarray | None = None,
    noise_level: float = 0.0,
    control_hz: float = 20.0,
    episode_id: str | None = None,
) -> tuple[Path, str]:
    """Append one upright online rollout episode into ``<root>/<outcome>/<task>_rollouts.h5``.

    Returns ``(hdf5_path, episode_id)``.
    """
    # Route episode into <root>/<outcome>/<task>_rollouts.h5 so MixtureWindowDataset can stratify by outcome.
    outcome = "online_success" if success else "online_failure"   # Stage-3 outcome subset name
    out_dir = Path(root).expanduser() / outcome                   # outcome subfolder under rollout buffer root
    out_dir.mkdir(parents=True, exist_ok=True)                    # create outcome directory on first collected rollout
    safe_task = task.replace("/", "_")                            # sanitize slashes so task maps to a single filename
    h5_path = out_dir / f"{safe_task}_rollouts.h5"                # appendable per-(outcome, task) HDF5 archive

    # Validate trajectory length and coerce actions, dones, and sparse rewards to canonical dtypes.
    act_arr = np.asarray(actions, dtype=np.float32)               # (T, action_dim) float32 raw env actions
    T = int(act_arr.shape[0])                                     # rollout length in raw control steps
    if T < 1:                                                     # reject empty rollouts loudly
        raise ValueError("cannot write empty rollout episode (T == 0)")
    dones_arr = np.zeros((T,), dtype=bool) if dones is None else np.asarray(dones, dtype=bool)  # (T,) bool termination mask
    if dones is None:                                             # synthesize terminal flag on the last step when omitted
        dones_arr[-1] = True                                      # mark final step as episode termination
    rew_arr = np.zeros((T,), dtype=np.float32) if rewards is None else np.asarray(rewards, dtype=np.float32)  # (T,) float32 rewards
    if rewards is None and success:                               # synthesize sparse +1.0 terminal reward for successful rollouts
        rew_arr[-1] = 1.0                                         # terminal reward used by value supervision

    # Append the episode group, metadata attributes, actions, and upright observations into the HDF5 file.
    with h5py.File(h5_path, "a") as f:                            # open in append mode so repeated rollouts accumulate per task
        f.attrs["task"] = task                                    # canonical task identifier
        f.attrs["prompt"] = prompt                                # file-level natural-language instruction fallback
        f.attrs["outcome"] = outcome                              # "online_success" or "online_failure"
        f.attrs["cameras"] = ",".join(rgb.keys())                 # comma-separated camera names recorded under obs/
        f.attrs["proprio_keys"] = ",".join(proprio.keys())        # comma-separated proprioception keys recorded under obs/
        f.attrs["control_hz"] = float(control_hz)                 # environment control frequency in Hz
        data_grp = f.require_group("data")                        # create or reuse top-level 'data' group
        if episode_id is None:                                    # auto-assign next zero-padded ep_NNNNN ID without collisions
            idx = len(data_grp)                                   # start probing from current episode count
            while f"ep_{idx:05d}" in data_grp:                    # skip over existing keys if earlier entries have gaps
                idx += 1                                          # advance candidate sequence number
            episode_id = f"ep_{idx:05d}"                          # zero-padded ID sorts chronologically under lexicographical order
        ep_grp = data_grp.create_group(episode_id)                # fail loudly if a caller-supplied episode_id already exists
        ep_grp.attrs["success"] = bool(success)                   # exact boolean outcome flag
        ep_grp.attrs["outcome"] = outcome                         # outcome category string ("online_success" | "online_failure")
        ep_grp.attrs["noise_level"] = float(noise_level)          # exploration noise magnitude recorded during collection
        ep_grp.attrs["prompt"] = prompt                           # exact language instruction conditioning this rollout
        ep_grp.create_dataset("actions", data=act_arr, dtype=np.float32)  # (T, action_dim) float32 raw env commands
        ep_grp.create_dataset("dones", data=dones_arr, dtype=bool)        # (T,) bool termination flags
        ep_grp.create_dataset("rewards", data=rew_arr, dtype=np.float32)  # (T,) float32 per-step rewards
        obs_grp = ep_grp.create_group("obs")                      # subgroup holding upright RGB and raw physical proprio
        for cam, frames in rgb.items():                           # write each camera stream as <cam>_rgb
            obs_grp.create_dataset(f"{cam}_rgb", data=np.asarray(frames, dtype=np.uint8), dtype=np.uint8)  # (T, H, W, 3) uint8 upright
        for key, arr in proprio.items():                          # write each raw physical proprioception channel
            obs_grp.create_dataset(key, data=np.asarray(arr, dtype=np.float32), dtype=np.float32)  # (T, d_k) float32 raw units
    return h5_path, episode_id                                    # archive path and assigned episode key


class RolloutSource:
    """``EpisodeSource`` plugin reading collected Stage-3 online rollout HDF5 files."""

    name: str = "rollouts"                                        # plugin identifier matching keeper/data/sources/rollouts/

    def __init__(self, cfg: RolloutDataConfig | Mapping[str, Any]):
        """Validate ``cfg`` via OmegaConf and initialize per-worker HDF5 handle cache."""
        if not isinstance(cfg, RolloutDataConfig):                # validate plain mapping / DictConfig strictly against schema
            cfg = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(RolloutDataConfig), dict(cfg)))  # unknown keys raise
        self.cfg: RolloutDataConfig = cfg                         # typed, validated rollout buffer config
        self.root = resolve_data_path(cfg.root, ENV_DATA_ROOT, "data/rollouts")  # resolve config path / env var / repo fallback
        self.control_hz: float = float(cfg.control_hz)            # control frequency exposed on EpisodeSource protocol
        self.all_proprio_keys: tuple[str, ...] = tuple(cfg.proprio_keys)  # full proprio schema for stats and caching
        self._handles: dict[Path, h5py.File] = {}                 # lazily opened read-only HDF5 handles cached per worker

    def _open(self, path: Path) -> h5py.File:
        """Open ``path`` lazily per worker process."""
        fh = self._handles.get(path)                              # reuse cached handle to avoid repeated HDF5 open/close cost
        if fh is None:                                            # open read-only handle on first access in this worker
            fh = h5py.File(path, "r")                             # read-only HDF5 file handle
            self._handles[path] = fh                              # store in per-worker cache
        return fh

    def discover_episodes(
        self,
        subsets: Sequence[str] | None = None,
        *,
        max_tasks: int | None = None,
        max_episodes_per_task: int | None = None,
    ) -> list[EpisodeMeta]:
        """Discover online rollout episodes in sorted order across requested outcome subsets."""
        # Resolve active outcome subsets and optional task/episode caps from args or config.
        active = list(self.cfg.subsets) if subsets is None else list(subsets)  # outcome folders (e.g. online_success, online_failure)
        cap_tasks = self.cfg.max_tasks if max_tasks is None else max_tasks     # optional per-subset task file cap
        cap_eps = self.cfg.max_episodes_per_task if max_episodes_per_task is None else max_episodes_per_task  # per-file episode cap

        # Scan each outcome folder's *_rollouts.h5 headers (without loading RGB) to build EpisodeMeta records.
        episodes: list[EpisodeMeta] = []                          # discovered rollout episode descriptors
        for subset in active:                                     # iterate requested outcome subsets in order
            sub_dir = self.root / subset                          # <root>/<outcome>/
            if not sub_dir.is_dir():                              # skip missing outcome folder (e.g. 0 failures collected yet)
                continue
            files = sorted(sub_dir.glob("*_rollouts.h5"))         # deterministic sorted per-task rollout archives
            if cap_tasks is not None:                             # optionally cap tasks per outcome subset
                files = files[:cap_tasks]                         # keep first cap_tasks task archives
            for h5_path in files:                                 # scan episode metadata inside each task archive
                rel_src = f"{subset}/{h5_path.name}"              # POSIX relative path under rollout root
                with h5py.File(h5_path, "r") as f:                # short-lived handle closed after header scan
                    if "data" not in f:                           # ignore empty or uninitialized archives safely
                        continue
                    task = str(f.attrs.get("task", h5_path.stem.removesuffix("_rollouts")))  # canonical task name
                    file_prompt = str(f.attrs.get("prompt", ""))  # file-level language prompt fallback
                    file_outcome = str(f.attrs.get("outcome", subset))  # file-level outcome fallback
                    ep_keys = sorted(f["data"].keys())            # sorted ep_00000, ep_00001, ... keys
                    if cap_eps is not None:                       # optionally cap episodes per task archive
                        ep_keys = ep_keys[:cap_eps]               # keep first cap_eps episodes deterministically
                    for eid in ep_keys:                           # build one EpisodeMeta per stored rollout
                        grp = f["data"][eid]                      # HDF5 group for this rollout episode
                        length = int(grp["actions"].shape[0])     # read step count from HDF5 shape header without loading arrays
                        prompt = str(grp.attrs.get("prompt", file_prompt))       # per-episode prompt (falls back to file attr)
                        outcome = str(grp.attrs.get("outcome", file_outcome))    # "online_success" or "online_failure"
                        success = bool(grp.attrs.get("success", outcome == "online_success"))  # boolean success label
                        noise_lvl = float(grp.attrs.get("noise_level", 0.0))     # exploration noise level used in collection
                        episodes.append(EpisodeMeta(              # portable descriptor consumed by datasets, caches, and audits
                            source=self.name,
                            subset=subset,
                            task=task,
                            episode_id=eid,
                            prompt=prompt,
                            length=length,
                            cache_rel_path=f"{self.name}/{subset}/{task}_tokens.h5",
                            source_rel_path=rel_src,
                            locator=str(h5_path),
                            success=success,
                            outcome=outcome,
                            noise_level=noise_lvl,
                        ))
        return episodes

    def get_splits(self) -> tuple[list[EpisodeMeta], dict[str, list[EpisodeMeta]]]:
        """Return ``(train_episodes, val_splits)`` honoring ``val_fraction`` and ``val_subsets``."""
        # Partition training subsets deterministically per task and attach any dedicated validation subsets.
        all_train = self.discover_episodes(self.cfg.subsets)      # discover all episodes in configured training subsets
        train_eps, heldout = split_episodes_by_task(              # deterministic per-task BLAKE2b train/val split
            all_train, val_fraction=self.cfg.val_fraction, seed=self.cfg.val_split_seed,
        )
        val_splits: dict[str, list[EpisodeMeta]] = {}             # named validation splits reported separately
        if heldout:                                               # add in-distribution holdout only when val_fraction > 0
            val_splits["train_heldout"] = heldout                 # held-out rollout episodes
        for vs in self.cfg.val_subsets:                           # discover each dedicated validation outcome subset
            val_splits[vs] = self.discover_episodes([vs])         # register under its subset name
        return train_eps, val_splits

    def _ep_group(self, ep: EpisodeMeta) -> h5py.Group:
        """Return the HDF5 group for ``ep``."""
        return self._open(Path(ep.locator))["data"][ep.episode_id]  # cached HDF5 handle -> data/<episode_id>

    def read_actions(self, ep: EpisodeMeta, indices: np.ndarray | None = None) -> np.ndarray:
        """Read raw env actions ``(len, action_dim)`` float32."""
        ds = self._ep_group(ep)["actions"]                        # HDF5 dataset of raw environment actions
        arr = ds[()] if indices is None else ds[indices]          # full episode or fancy-indexed window timesteps
        return np.asarray(arr, dtype=np.float32)                  # (len, action_dim) float32 raw env commands

    def read_proprio(
        self,
        ep: EpisodeMeta,
        proprio_keys: Sequence[str],
        indices: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Read requested proprioception fields ``{key: (len, d_k) float32}``."""
        obs = self._ep_group(ep)["obs"]                           # HDF5 obs subgroup holding proprioception datasets
        out: dict[str, np.ndarray] = {}                           # {proprio_key: (len, d_k) float32} in raw physical units
        for k in proprio_keys:                                    # preserve requested key order
            if k not in obs:                                      # fail loudly rather than silently dropping a proprio field
                raise KeyError(f"proprio key {k!r} missing in {ep.locator}:{ep.episode_id}")
            ds = obs[k]                                           # HDF5 dataset for this proprioception field
            arr = ds[()] if indices is None else ds[indices]      # full episode or selected window steps
            out[k] = np.asarray(arr, dtype=np.float32)            # (len, d_k) float32 raw physical units
        return out

    def read_rgb(
        self,
        ep: EpisodeMeta,
        cameras: Sequence[str],
        indices: np.ndarray | None = None,
    ) -> np.ndarray:
        """Read upright, un-mirrored RGB frames ``(len, n_cam, H, W, 3)`` uint8."""
        # Read each already-upright camera stream and stack along the camera axis.
        obs = self._ep_group(ep)["obs"]                           # HDF5 obs subgroup holding <cam>_rgb datasets
        arrays: list[np.ndarray] = []                             # list of (len, H, W, 3) uint8 arrays per camera
        for cam in cameras:                                       # preserve caller's camera ordering
            key = f"{cam}_rgb"                                    # rollout writer stores each camera under "<cam>_rgb"
            if key not in obs:                                    # fail loudly if requested camera is missing
                raise KeyError(f"camera {cam!r} ({key}) missing in {ep.locator}:{ep.episode_id}")
            ds = obs[key]                                         # HDF5 RGB dataset (already upright, un-mirrored at write time)
            arr = ds[()] if indices is None else ds[indices]      # full episode or window timesteps
            arrays.append(np.asarray(arr, dtype=np.uint8))        # (len, H, W, 3) uint8 upright
        return np.stack(arrays, axis=1)                           # (len, n_cam, H, W, 3) uint8

    def read_episode(
        self,
        ep: EpisodeMeta,
        *,
        cameras: Sequence[str] | None = None,
        proprio_keys: Sequence[str] | None = None,
        load_rgb: bool = True,
    ) -> EpisodeData:
        """Read one full rollout episode into memory."""
        # Load actions, proprio, optional RGB, and termination/reward series into an EpisodeData record.
        cams = self.cfg.cameras if cameras is None else cameras   # fall back to configured camera list
        pkeys = self.cfg.proprio_keys if proprio_keys is None else proprio_keys  # fall back to configured proprio keys
        grp = self._ep_group(ep)                                  # cached HDF5 handle -> data/<episode_id>
        acts = self.read_actions(ep)                              # (T, action_dim) float32 raw env actions
        parts = self.read_proprio(ep, pkeys)                      # {key: (T, d_k) float32} raw physical proprioception
        rgb = self.read_rgb(ep, cams) if load_rgb else None       # (T, n_cam, H, W, 3) uint8 upright, or None if skipped
        return EpisodeData(                                       # canonical full-episode record
            meta=ep,
            actions=acts,
            proprio=concat_proprio(parts, pkeys),                 # (T, d_prop) float32 concatenated proprio vector
            proprio_parts=parts,
            dones=np.asarray(grp["dones"][()], dtype=bool),       # (T,) bool termination mask
            rewards=np.asarray(grp["rewards"][()], dtype=np.float32),  # (T,) float32 rewards
            rgb=rgb,
        )

    def close(self) -> None:
        """Close all open HDF5 file handles held by this source."""
        for fh in self._handles.values():                         # close every cached worker handle cleanly
            try:
                fh.close()                                        # release OS file descriptor and HDF5 state
            except Exception:                                     # ignore already-closed or detached HDF5 handles
                pass
        self._handles.clear()                                     # empty cache so future reads re-open lazily


def audit_rollout_buffer(source: RolloutSource) -> dict[str, Any]:
    """Summarize per-task pass/fail counts and noise levels before Stage-3a training (docs/keeper_training.md §5)."""
    # Tally online_success vs. online_failure counts per task and overall before Stage-3a training.
    episodes = source.discover_episodes()                         # discover every stored rollout across configured subsets
    by_task: dict[str, dict[str, int]] = {}                       # {task: {"online_success": int, "online_failure": int}}
    n_success = 0                                                 # global count of successful online rollouts
    n_failure = 0                                                 # global count of failed online rollouts
    for ep in episodes:                                           # aggregate outcome counts across all discovered episodes
        rec = by_task.setdefault(ep.task, {"online_success": 0, "online_failure": 0})  # init per-task counters lazily
        if ep.success:                                            # rollout solved the task
            rec["online_success"] += 1                            # increment per-task success count
            n_success += 1                                        # increment global success count
        else:
            rec["online_failure"] += 1                            # increment per-task failure count
            n_failure += 1                                        # increment global failure count
    total = n_success + n_failure                                 # total rollouts in buffer
    return {                                                      # structured summary for CLI audit & Stage-3 readiness checks
        "total_episodes": total,
        "online_success": n_success,
        "online_failure": n_failure,
        "success_rate": (n_success / total) if total > 0 else 0.0,  # guard against division by zero on empty buffer
        "per_task": by_task,
    }
