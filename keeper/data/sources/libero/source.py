"""LIBERO HDF5 ``EpisodeSource`` plugin and pure HDF5/NumPy reader helpers.

Kept strictly free of ``torch``, ``keeper.models.*``, and ``keeper.encoders.*``
imports so inspection, download verification, and stats computation stay fast
and decoupled from model code.

Standard LIBERO HDF5 layout on disk::

    <root>/<suite>/<task_name>_demo.hdf5
      data/
        attrs["problem_info"]       optional JSON containing {"language_instruction": ...}
        demo_0/
          actions                   (T, 7) float64/32 OSC_POSE in [-1, 1]
          dones                     (T,) int/bool
          rewards                   (T,) float
          states                    (T, d_state) full MuJoCo sim state (for replay)
          obs/
            agentview_rgb           (T, H, W, 3) uint8, OpenGL bottom-row-first (upside down)
            eye_in_hand_rgb         (T, H, W, 3) uint8, OpenGL bottom-row-first (upside down)
            ee_pos                  (T, 3) end-effector xyz in meters
            ee_ori                  (T, 3) end-effector orientation (axis-angle, radians)
            gripper_states          (T, 2) finger positions in meters
            joint_states            (T, 7) Franka Panda joint angles in radians
        demo_1/ ...

Image orientation convention
----------------------------
MuJoCo renders OpenGL frames bottom-row-first, so raw LIBERO HDF5 images are
**upside down** (not left-right mirrored). ``orient_libero_frame`` applies a
pure vertical flip (``img[..., ::-1, :, :]``) so frames are upright **and**
un-mirrored (left stays left, text reads forwards for SmolVLM). ``LiberoSource``
applies this inside ``read_rgb`` and ``read_episode`` so downstream datasets,
caches, and models never see MuJoCo's OpenGL inversion.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any

import h5py
import numpy as np
from omegaconf import OmegaConf

from keeper.data.base import EpisodeData, EpisodeMeta, concat_proprio, split_episodes_by_task
from keeper.data.config import ENV_DATA_ROOT, resolve_data_path
from .config import (
    CAMERA_HDF5_KEYS,
    DEFAULT_CAMERAS,
    DEFAULT_PROPRIO_KEYS,
    LIBERO_HZ,
    LiberoDataConfig,
)

_SCENE_PREFIX_RE = re.compile(r"^(?:[A-Z0-9]+_)+SCENE\d+_")      # e.g. KITCHEN_SCENE3_ or LIVING_ROOM_SCENE1_
_DEMO_KEY_RE = re.compile(r"^demo_(\d+)$")                        # numeric sort for demo_0, demo_1, ..., demo_49


@dataclass(frozen=True)
class TaskFileInfo:
    """Metadata for one discovered LIBERO task HDF5 file (portable across OSes via ``rel_path``)."""

    suite: str                                                    # e.g. "libero_spatial"
    task: str                                                     # task stem without trailing "_demo"
    rel_path: str                                                 # POSIX relative path "<suite>/<filename>.hdf5"
    path: Path                                                    # local filesystem path on this machine
    prompt: str                                                   # natural-language task instruction


def orient_libero_frame(img: np.ndarray, *, flip_vertical: bool = True) -> np.ndarray:
    """Convert raw MuJoCo/LIBERO RGB frames ``(..., H, W, 3)`` to upright, un-mirrored orientation.

    A pure vertical flip (height axis only, ``img[..., ::-1, :, :]``) corrects
    MuJoCo's OpenGL bottom-row-first layout without mirroring left and right.
    Returns a contiguous array so PyTorch ``torch.from_numpy`` never sees
    negative strides.
    """
    if img.ndim < 3 or img.shape[-1] != 3:
        raise ValueError(f"expected RGB array with shape (..., H, W, 3), got {tuple(img.shape)}")
    if not flip_vertical:
        return np.ascontiguousarray(img)
    return np.ascontiguousarray(img[..., ::-1, :, :])             # flip height only: upright, un-mirrored


def parse_task_prompt(hdf5_path: Path, h5_file: h5py.File | None = None) -> str:
    """Extract the natural-language task instruction from HDF5 ``problem_info`` or the filename."""
    if h5_file is not None and "data" in h5_file:
        raw_info = h5_file["data"].attrs.get("problem_info")
        if raw_info is not None:
            text = raw_info.decode("utf-8") if isinstance(raw_info, (bytes, bytearray)) else str(raw_info)
            try:
                parsed = json.loads(text)
                instr = parsed.get("language_instruction")
                if isinstance(instr, str) and instr.strip():
                    return instr.strip()
            except json.JSONDecodeError:
                pass                                              # fall back to filename parsing below

    stem = hdf5_path.stem
    if stem.endswith("_demo"):                                    # standard LIBERO suffix
        stem = stem[: -len("_demo")]
    stem = _SCENE_PREFIX_RE.sub("", stem)                         # strip KITCHEN_SCENE3_ / STUDY_SCENE1_ prefixes
    return stem.replace("_", " ").strip()


def task_name_from_path(hdf5_path: Path) -> str:
    """Canonical task identifier from a LIBERO HDF5 filename (stem without trailing ``_demo``)."""
    stem = hdf5_path.stem
    return stem[: -len("_demo")] if stem.endswith("_demo") else stem


def list_demo_keys(h5_file: h5py.File) -> list[str]:
    """Return all ``demo_*`` keys inside ``h5_file['data']`` sorted numerically (``demo_0``, ``demo_1``, ...)."""
    if "data" not in h5_file:
        raise KeyError(f"HDF5 file {h5_file.filename!r} has no top-level 'data' group")
    keys = [k for k in h5_file["data"].keys() if _DEMO_KEY_RE.match(k)]
    if not keys:
        raise ValueError(f"HDF5 file {h5_file.filename!r} contains no demo_* groups under 'data'")
    return sorted(keys, key=lambda k: int(_DEMO_KEY_RE.match(k).group(1)))  # type: ignore[union-attr]


def discover_task_files(
    root: str | Path,
    suites: Sequence[str],
    *,
    max_tasks: int | None = None,
) -> list[TaskFileInfo]:
    """Discover LIBERO ``*.hdf5`` task files under ``<root>/<suite>/`` in deterministic sorted order."""
    root_path = Path(root)
    if not root_path.exists():
        raise FileNotFoundError(f"LIBERO data root does not exist: {root_path}")

    found: list[TaskFileInfo] = []
    for suite in suites:
        suite_dir = root_path / suite
        if not suite_dir.is_dir():
            raise FileNotFoundError(f"missing LIBERO suite directory: {suite_dir} "
                                    f"(download with `uv run python -m keeper.download --suites {suite} --out {root_path}`)")
        files = sorted(p for p in suite_dir.iterdir() if p.is_file() and p.suffix == ".hdf5")
        if not files:
            raise FileNotFoundError(f"no .hdf5 files found in {suite_dir}")
        if max_tasks is not None:
            files = files[:max_tasks]
        for path in files:
            with h5py.File(path, "r") as f:
                prompt = parse_task_prompt(path, f)
            rel_path = path.relative_to(root_path).as_posix()     # POSIX relative path for cross-OS SSD portability
            found.append(TaskFileInfo(
                suite=suite,
                task=task_name_from_path(path),
                rel_path=rel_path,
                path=path,
                prompt=prompt,
            ))
    return found


def extract_proprio_parts(
    obs_group: h5py.Group,
    proprio_keys: Sequence[str],
    indices: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Read each requested proprioception field from ``obs_group`` as ``(T, d)`` float32, failing loudly if missing."""
    available = sorted(obs_group.keys())
    parts: dict[str, np.ndarray] = {}
    for key in proprio_keys:
        if key not in obs_group:
            raise KeyError(f"missing proprioception key {key!r} in HDF5 obs group; available keys: {available}")
        raw = obs_group[key][()] if indices is None else obs_group[key][indices]
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 1:                                         # promote scalar per-step series to (T, 1)
            arr = arr[:, None]
        if arr.ndim != 2:
            raise ValueError(f"expected 2D proprio array for {key!r}, got shape {tuple(arr.shape)}")
        parts[key] = arr
    return parts


def read_demo(
    hdf5_path: str | Path,
    demo_key: str,
    *,
    suite: str = "",
    cameras: Sequence[str] = DEFAULT_CAMERAS,
    proprio_keys: Sequence[str] = DEFAULT_PROPRIO_KEYS,
    flip_vertical: bool = True,
    load_rgb: bool = True,
) -> EpisodeData:
    """Read one full demonstration directly from a LIBERO HDF5 file into an ``EpisodeData`` record."""
    path = Path(hdf5_path)
    resolved_suite = suite or path.parent.name
    task = task_name_from_path(path)
    with h5py.File(path, "r") as f:
        if "data" not in f or demo_key not in f["data"]:
            raise KeyError(f"{path}: demo {demo_key!r} not found under 'data'")
        prompt = parse_task_prompt(path, f)
        grp = f["data"][demo_key]
        obs = grp["obs"]

        actions = np.asarray(grp["actions"][()], dtype=np.float32)         # (T, 7)
        t = actions.shape[0]
        proprio_parts = extract_proprio_parts(obs, proprio_keys)
        proprio = concat_proprio(proprio_parts, proprio_keys)              # (T, d_prop)
        dones = np.asarray(grp["dones"][()], dtype=bool) if "dones" in grp else np.zeros((t,), dtype=bool)
        rewards = np.asarray(grp["rewards"][()], dtype=np.float32) if "rewards" in grp else np.zeros((t,), dtype=np.float32)
        extra: dict[str, Any] = {}
        if "states" in grp:
            extra["states"] = np.asarray(grp["states"][()], dtype=np.float64)

        rgb: np.ndarray | None = None
        if load_rgb:
            cam_arrays = []
            for cam in cameras:
                h5_key = CAMERA_HDF5_KEYS[cam]
                if h5_key not in obs:
                    raise KeyError(f"{path}/{demo_key}: missing camera key {h5_key!r}; available: {sorted(obs.keys())}")
                frames = np.asarray(obs[h5_key][()], dtype=np.uint8)       # (T, H, W, 3) raw OpenGL orientation
                cam_arrays.append(orient_libero_frame(frames, flip_vertical=flip_vertical))
            rgb = np.stack(cam_arrays, axis=1)                             # (T, n_cam, H, W, 3) uint8 upright

    meta = EpisodeMeta(
        source="libero",
        subset=resolved_suite,
        task=task,
        episode_id=demo_key,
        prompt=prompt,
        length=t,
        cache_rel_path=f"libero/{resolved_suite}/{task}_tokens.h5",
        source_rel_path=f"{resolved_suite}/{path.name}",
        locator=path,
    )
    return EpisodeData(
        meta=meta,
        actions=actions,
        proprio=proprio,
        proprio_parts=proprio_parts,
        dones=dones,
        rewards=rewards,
        rgb=rgb,
        extra=extra,
    )


class LiberoSource:
    """``EpisodeSource`` plugin reading LIBERO HDF5 suites with lazy per-worker file handles.

    Args:
        cfg: ``LiberoDataConfig`` or mapping validated strictly against
            ``LiberoDataConfig``.
    """

    name: str = "libero"
    control_hz: float = LIBERO_HZ
    all_proprio_keys: tuple[str, ...] = DEFAULT_PROPRIO_KEYS

    def __init__(self, cfg: LiberoDataConfig | Mapping[str, Any]):
        """Validate ``cfg``, resolve portable root path, and initialize empty per-worker handle cache."""
        if not isinstance(cfg, LiberoDataConfig):
            cfg = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(LiberoDataConfig), dict(cfg)))
        self.cfg: LiberoDataConfig = cfg
        self.root = resolve_data_path(cfg.root, ENV_DATA_ROOT, "data/libero")
        self._handles: dict[Path, h5py.File] = {}                 # lazily opened per worker; cleared on pickle

    def cache_attrs(self) -> dict[str, Any]:
        """Source-specific cache validity metadata written into cached token HDF5 files."""
        return {"flip_vertical": bool(self.cfg.flip_vertical)}

    def _open(self, path: Path) -> h5py.File:
        """Return a per-worker cached read-only ``h5py.File`` handle for ``path``."""
        handle = self._handles.get(path)
        if handle is None or not handle.id.valid:
            handle = h5py.File(path, "r")
            self._handles[path] = handle
        return handle

    def close(self) -> None:
        """Close any open LIBERO HDF5 file handles held by this worker."""
        for h in self._handles.values():
            if h.id.valid:
                h.close()
        self._handles.clear()

    def __getstate__(self) -> dict[str, Any]:
        """Drop unpicklable HDF5 handles before spawning DataLoader workers."""
        state = self.__dict__.copy()
        state["_handles"] = {}
        return state

    def discover_episodes(
        self,
        subsets: Sequence[str] | None = None,
        *,
        max_tasks: int | None = None,
        max_episodes_per_task: int | None = None,
    ) -> list[EpisodeMeta]:
        """Discover LIBERO demos under ``subsets`` (defaults to ``cfg.suites``) without loading RGB frames."""
        active_suites = list(self.cfg.suites) if subsets is None else list(subsets)
        task_cap = self.cfg.max_tasks if max_tasks is None else max_tasks
        ep_cap = self.cfg.max_episodes_per_task if max_episodes_per_task is None else max_episodes_per_task

        task_files = discover_task_files(self.root, active_suites, max_tasks=task_cap)
        episodes: list[EpisodeMeta] = []
        for info in task_files:
            with h5py.File(info.path, "r") as f:
                demos = list_demo_keys(f)
                if ep_cap is not None:
                    demos = demos[:ep_cap]
                for dk in demos:
                    raw_len = int(f["data"][dk]["actions"].shape[0])
                    episodes.append(EpisodeMeta(
                        source=self.name,
                        subset=info.suite,
                        task=info.task,
                        episode_id=dk,
                        prompt=info.prompt,
                        length=raw_len,
                        cache_rel_path=f"{self.name}/{info.suite}/{info.task}_tokens.h5",
                        source_rel_path=info.rel_path,
                        locator=info.path,
                    ))
        return episodes

    def get_splits(self) -> tuple[list[EpisodeMeta], dict[str, list[EpisodeMeta]]]:
        """Build ``(train_episodes, named_val_splits)`` honoring both ``val_suites`` and ``val_fraction``.

        - ``cfg.suites`` are partitioned per task with deterministic random
          sampling (``cfg.val_fraction``, ``cfg.val_split_seed``); held-out
          episodes become ``val_splits["train_heldout"]`` when non-empty.
        - Every suite in ``cfg.val_suites`` becomes its own named entry
          ``val_splits[suite]``.
        """
        train_all = self.discover_episodes(subsets=self.cfg.suites)
        train_eps, heldout_eps = split_episodes_by_task(
            train_all,
            val_fraction=self.cfg.val_fraction,
            seed=self.cfg.val_split_seed,
        )
        val_splits: dict[str, list[EpisodeMeta]] = {}
        if heldout_eps:
            val_splits["train_heldout"] = heldout_eps
        for vs in self.cfg.val_suites:
            val_splits[vs] = self.discover_episodes(subsets=[vs])
        return train_eps, val_splits

    def _demo_group(self, ep: EpisodeMeta) -> h5py.Group:
        """Open ``ep``'s HDF5 file lazily and return its ``data/<episode_id>`` group."""
        path = Path(ep.locator) if ep.locator is not None else self.root / Path(*ep.source_rel_path.split("/"))
        return self._open(path)["data"][ep.episode_id]

    def read_actions(self, ep: EpisodeMeta, indices: np.ndarray | None = None) -> np.ndarray:
        """Read raw 7-D ``OSC_POSE`` actions ``(len, 7)`` float32 for ``ep``."""
        grp = self._demo_group(ep)
        raw = grp["actions"][()] if indices is None else grp["actions"][indices]
        return np.asarray(raw, dtype=np.float32)

    def read_proprio(
        self,
        ep: EpisodeMeta,
        proprio_keys: Sequence[str],
        indices: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Read requested LIBERO proprioception arrays as ``{key: (len, d_k) float32}``."""
        obs_grp = self._demo_group(ep)["obs"]
        return extract_proprio_parts(obs_grp, proprio_keys, indices=indices)

    def read_rgb(
        self,
        ep: EpisodeMeta,
        cameras: Sequence[str],
        indices: np.ndarray | None = None,
    ) -> np.ndarray:
        """Read upright, un-mirrored RGB frames ``(len, n_cam, H, W, 3)`` uint8."""
        obs_grp = self._demo_group(ep)["obs"]
        cam_arrays = []
        for cam in cameras:
            if cam not in CAMERA_HDF5_KEYS:
                raise KeyError(f"unknown LIBERO camera {cam!r}; expected one of {tuple(CAMERA_HDF5_KEYS)}")
            h5_key = CAMERA_HDF5_KEYS[cam]
            if h5_key not in obs_grp:
                raise KeyError(f"{ep.source_rel_path}/{ep.episode_id}: missing camera key {h5_key!r}")
            raw = obs_grp[h5_key][()] if indices is None else obs_grp[h5_key][indices]
            frames = np.asarray(raw, dtype=np.uint8)              # (T, H, W, 3) raw OpenGL orientation
            cam_arrays.append(orient_libero_frame(frames, flip_vertical=self.cfg.flip_vertical))
        return np.stack(cam_arrays, axis=1)                       # (T, n_cam, H, W, 3) uint8 upright

    def read_episode(
        self,
        ep: EpisodeMeta,
        *,
        cameras: Sequence[str] | None = None,
        proprio_keys: Sequence[str] | None = None,
        load_rgb: bool = True,
    ) -> EpisodeData:
        """Read one full LIBERO demonstration into an ``EpisodeData`` record."""
        path = Path(ep.locator) if ep.locator is not None else self.root / Path(*ep.source_rel_path.split("/"))
        return read_demo(
            path,
            ep.episode_id,
            suite=ep.subset,
            cameras=self.cfg.cameras if cameras is None else cameras,
            proprio_keys=self.cfg.proprio_keys if proprio_keys is None else proprio_keys,
            flip_vertical=self.cfg.flip_vertical,
            load_rgb=load_rgb,
        )
