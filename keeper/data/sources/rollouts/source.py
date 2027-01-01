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
    outcome = "online_success" if success else "online_failure"
    out_dir = Path(root).expanduser() / outcome
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_task = task.replace("/", "_")
    h5_path = out_dir / f"{safe_task}_rollouts.h5"

    act_arr = np.asarray(actions, dtype=np.float32)
    T = int(act_arr.shape[0])
    if T < 1:
        raise ValueError("cannot write empty rollout episode (T == 0)")
    dones_arr = np.zeros((T,), dtype=bool) if dones is None else np.asarray(dones, dtype=bool)
    if dones is None:
        dones_arr[-1] = True
    rew_arr = np.zeros((T,), dtype=np.float32) if rewards is None else np.asarray(rewards, dtype=np.float32)
    if rewards is None and success:
        rew_arr[-1] = 1.0

    with h5py.File(h5_path, "a") as f:
        f.attrs["task"] = task
        f.attrs["prompt"] = prompt
        f.attrs["outcome"] = outcome
        f.attrs["cameras"] = ",".join(rgb.keys())
        f.attrs["proprio_keys"] = ",".join(proprio.keys())
        f.attrs["control_hz"] = float(control_hz)
        data_grp = f.require_group("data")
        if episode_id is None:
            idx = len(data_grp)
            while f"ep_{idx:05d}" in data_grp:
                idx += 1
            episode_id = f"ep_{idx:05d}"
        ep_grp = data_grp.create_group(episode_id)
        ep_grp.attrs["success"] = bool(success)
        ep_grp.attrs["outcome"] = outcome
        ep_grp.attrs["noise_level"] = float(noise_level)
        ep_grp.attrs["prompt"] = prompt
        ep_grp.create_dataset("actions", data=act_arr, dtype=np.float32)
        ep_grp.create_dataset("dones", data=dones_arr, dtype=bool)
        ep_grp.create_dataset("rewards", data=rew_arr, dtype=np.float32)
        obs_grp = ep_grp.create_group("obs")
        for cam, frames in rgb.items():
            obs_grp.create_dataset(f"{cam}_rgb", data=np.asarray(frames, dtype=np.uint8), dtype=np.uint8)
        for key, arr in proprio.items():
            obs_grp.create_dataset(key, data=np.asarray(arr, dtype=np.float32), dtype=np.float32)
    return h5_path, episode_id


class RolloutSource:
    """``EpisodeSource`` plugin reading collected Stage-3 online rollout HDF5 files."""

    name: str = "rollouts"

    def __init__(self, cfg: RolloutDataConfig | Mapping[str, Any]):
        """Validate ``cfg`` via OmegaConf and initialize per-worker HDF5 handle cache."""
        if not isinstance(cfg, RolloutDataConfig):
            cfg = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(RolloutDataConfig), dict(cfg)))
        self.cfg: RolloutDataConfig = cfg
        self.root = resolve_data_path(cfg.root, ENV_DATA_ROOT, "data/rollouts")
        self.control_hz: float = float(cfg.control_hz)
        self.all_proprio_keys: tuple[str, ...] = tuple(cfg.proprio_keys)
        self._handles: dict[Path, h5py.File] = {}

    def _open(self, path: Path) -> h5py.File:
        """Open ``path`` lazily per worker process."""
        fh = self._handles.get(path)
        if fh is None:
            fh = h5py.File(path, "r")
            self._handles[path] = fh
        return fh

    def discover_episodes(
        self,
        subsets: Sequence[str] | None = None,
        *,
        max_tasks: int | None = None,
        max_episodes_per_task: int | None = None,
    ) -> list[EpisodeMeta]:
        """Discover online rollout episodes in sorted order across requested outcome subsets."""
        active = list(self.cfg.subsets) if subsets is None else list(subsets)
        cap_tasks = self.cfg.max_tasks if max_tasks is None else max_tasks
        cap_eps = self.cfg.max_episodes_per_task if max_episodes_per_task is None else max_episodes_per_task

        episodes: list[EpisodeMeta] = []
        for subset in active:
            sub_dir = self.root / subset
            if not sub_dir.is_dir():
                continue
            files = sorted(sub_dir.glob("*_rollouts.h5"))
            if cap_tasks is not None:
                files = files[:cap_tasks]
            for h5_path in files:
                rel_src = f"{subset}/{h5_path.name}"
                with h5py.File(h5_path, "r") as f:
                    if "data" not in f:
                        continue
                    task = str(f.attrs.get("task", h5_path.stem.removesuffix("_rollouts")))
                    file_prompt = str(f.attrs.get("prompt", ""))
                    file_outcome = str(f.attrs.get("outcome", subset))
                    ep_keys = sorted(f["data"].keys())
                    if cap_eps is not None:
                        ep_keys = ep_keys[:cap_eps]
                    for eid in ep_keys:
                        grp = f["data"][eid]
                        length = int(grp["actions"].shape[0])
                        prompt = str(grp.attrs.get("prompt", file_prompt))
                        outcome = str(grp.attrs.get("outcome", file_outcome))
                        success = bool(grp.attrs.get("success", outcome == "online_success"))
                        noise_lvl = float(grp.attrs.get("noise_level", 0.0))
                        episodes.append(EpisodeMeta(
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
        all_train = self.discover_episodes(self.cfg.subsets)
        train_eps, heldout = split_episodes_by_task(
            all_train, val_fraction=self.cfg.val_fraction, seed=self.cfg.val_split_seed,
        )
        val_splits: dict[str, list[EpisodeMeta]] = {}
        if heldout:
            val_splits["train_heldout"] = heldout
        for vs in self.cfg.val_subsets:
            val_splits[vs] = self.discover_episodes([vs])
        return train_eps, val_splits

    def _ep_group(self, ep: EpisodeMeta) -> h5py.Group:
        """Return the HDF5 group for ``ep``."""
        return self._open(Path(ep.locator))["data"][ep.episode_id]

    def read_actions(self, ep: EpisodeMeta, indices: np.ndarray | None = None) -> np.ndarray:
        """Read raw env actions ``(len, action_dim)`` float32."""
        ds = self._ep_group(ep)["actions"]
        arr = ds[()] if indices is None else ds[indices]
        return np.asarray(arr, dtype=np.float32)

    def read_proprio(
        self,
        ep: EpisodeMeta,
        proprio_keys: Sequence[str],
        indices: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Read requested proprioception fields ``{key: (len, d_k) float32}``."""
        obs = self._ep_group(ep)["obs"]
        out: dict[str, np.ndarray] = {}
        for k in proprio_keys:
            if k not in obs:
                raise KeyError(f"proprio key {k!r} missing in {ep.locator}:{ep.episode_id}")
            ds = obs[k]
            arr = ds[()] if indices is None else ds[indices]
            out[k] = np.asarray(arr, dtype=np.float32)
        return out

    def read_rgb(
        self,
        ep: EpisodeMeta,
        cameras: Sequence[str],
        indices: np.ndarray | None = None,
    ) -> np.ndarray:
        """Read upright, un-mirrored RGB frames ``(len, n_cam, H, W, 3)`` uint8."""
        obs = self._ep_group(ep)["obs"]
        arrays: list[np.ndarray] = []
        for cam in cameras:
            key = f"{cam}_rgb"
            if key not in obs:
                raise KeyError(f"camera {cam!r} ({key}) missing in {ep.locator}:{ep.episode_id}")
            ds = obs[key]
            arr = ds[()] if indices is None else ds[indices]
            arrays.append(np.asarray(arr, dtype=np.uint8))
        return np.stack(arrays, axis=1)

    def read_episode(
        self,
        ep: EpisodeMeta,
        *,
        cameras: Sequence[str] | None = None,
        proprio_keys: Sequence[str] | None = None,
        load_rgb: bool = True,
    ) -> EpisodeData:
        """Read one full rollout episode into memory."""
        cams = self.cfg.cameras if cameras is None else cameras
        pkeys = self.cfg.proprio_keys if proprio_keys is None else proprio_keys
        grp = self._ep_group(ep)
        acts = self.read_actions(ep)
        parts = self.read_proprio(ep, pkeys)
        rgb = self.read_rgb(ep, cams) if load_rgb else None
        return EpisodeData(
            meta=ep,
            actions=acts,
            proprio=concat_proprio(parts, pkeys),
            proprio_parts=parts,
            dones=np.asarray(grp["dones"][()], dtype=bool),
            rewards=np.asarray(grp["rewards"][()], dtype=np.float32),
            rgb=rgb,
        )

    def close(self) -> None:
        """Close all open HDF5 file handles held by this source."""
        for fh in self._handles.values():
            try:
                fh.close()
            except Exception:
                pass
        self._handles.clear()


def audit_rollout_buffer(source: RolloutSource) -> dict[str, Any]:
    """Summarize per-task pass/fail counts and noise levels before Stage-3a training (docs/keeper_training.md §5)."""
    episodes = source.discover_episodes()
    by_task: dict[str, dict[str, int]] = {}
    n_success = 0
    n_failure = 0
    for ep in episodes:
        rec = by_task.setdefault(ep.task, {"online_success": 0, "online_failure": 0})
        if ep.success:
            rec["online_success"] += 1
            n_success += 1
        else:
            rec["online_failure"] += 1
            n_failure += 1
    total = n_success + n_failure
    return {
        "total_episodes": total,
        "online_success": n_success,
        "online_failure": n_failure,
        "success_rate": (n_success / total) if total > 0 else 0.0,
        "per_task": by_task,
    }
