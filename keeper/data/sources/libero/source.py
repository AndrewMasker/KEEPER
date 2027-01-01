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
    # Validate RGB channel layout before flipping MuJoCo's OpenGL bottom-row-first frames.
    if img.ndim < 3 or img.shape[-1] != 3:                        # accept single (H, W, 3) or batched (..., H, W, 3)
        raise ValueError(f"expected RGB array with shape (..., H, W, 3), got {tuple(img.shape)}")
    if not flip_vertical:                                         # allow disabling flip for diagnostics or pre-flipped fixtures
        return np.ascontiguousarray(img)                          # contiguous copy guarantees positive strides for PyTorch
    return np.ascontiguousarray(img[..., ::-1, :, :])             # flip height axis only (upright, un-mirrored) and make contiguous


def parse_task_prompt(hdf5_path: Path, h5_file: h5py.File | None = None) -> str:
    """Extract the natural-language task instruction from HDF5 ``problem_info`` or the filename."""
    # Prefer the exact natural-language instruction stored in HDF5 problem_info JSON metadata.
    if h5_file is not None and "data" in h5_file:                 # standard LIBERO files store metadata attrs on the 'data' group
        raw_info = h5_file["data"].attrs.get("problem_info")      # JSON blob written by robosuite/LIBERO when recording demos
        if raw_info is not None:                                  # decode bytes or str attribute into JSON text
            text = raw_info.decode("utf-8") if isinstance(raw_info, (bytes, bytearray)) else str(raw_info)  # h5py may return bytes
            try:
                parsed = json.loads(text)                         # deserialize {"language_instruction": ..., ...}
                instr = parsed.get("language_instruction")        # exact BDDL language prompt for this task
                if isinstance(instr, str) and instr.strip():      # use non-empty instruction verbatim
                    return instr.strip()                          # trim surrounding whitespace
            except json.JSONDecodeError:                          # malformed JSON attribute in custom/legacy HDF5 files
                pass                                              # fall back to filename parsing below

    # Fall back to deriving the prompt from the LIBERO HDF5 filename convention.
    stem = hdf5_path.stem                                         # filename without ".hdf5"
    if stem.endswith("_demo"):                                    # strip standard LIBERO demonstration suffix
        stem = stem[: -len("_demo")]                              # remove trailing "_demo"
    stem = _SCENE_PREFIX_RE.sub("", stem)                         # strip scene prefixes like KITCHEN_SCENE3_ or STUDY_SCENE1_
    return stem.replace("_", " ").strip()                         # convert snake_case task slug to natural-language words


def task_name_from_path(hdf5_path: Path) -> str:
    """Canonical task identifier from a LIBERO HDF5 filename (stem without trailing ``_demo``)."""
    stem = hdf5_path.stem                                         # filename without ".hdf5"
    return stem[: -len("_demo")] if stem.endswith("_demo") else stem  # matches LIBERO BDDL filename stem


def list_demo_keys(h5_file: h5py.File) -> list[str]:
    """Return all ``demo_*`` keys inside ``h5_file['data']`` sorted numerically (``demo_0``, ``demo_1``, ...)."""
    if "data" not in h5_file:                                     # verify standard LIBERO top-level group exists
        raise KeyError(f"HDF5 file {h5_file.filename!r} has no top-level 'data' group")
    keys = [k for k in h5_file["data"].keys() if _DEMO_KEY_RE.match(k)]  # ignore non-demo metadata keys under 'data'
    if not keys:                                                  # fail loudly on empty or corrupted task HDF5 files
        raise ValueError(f"HDF5 file {h5_file.filename!r} contains no demo_* groups under 'data'")
    # Sort by parsed integer index so demo_2 comes before demo_10 (not lexicographical order).
    return sorted(keys, key=lambda k: int(_DEMO_KEY_RE.match(k).group(1)))  # type: ignore[union-attr]


def discover_task_files(
    root: str | Path,
    suites: Sequence[str],
    *,
    max_tasks: int | None = None,
) -> list[TaskFileInfo]:
    """Discover LIBERO ``*.hdf5`` task files under ``<root>/<suite>/`` in deterministic sorted order."""
    # Validate root directory before scanning per-suite subfolders.
    root_path = Path(root)                                        # accept str or Path
    if not root_path.exists():                                    # fail fast with a clear message if data root is unmounted/missing
        raise FileNotFoundError(f"LIBERO data root does not exist: {root_path}")

    # Walk each requested suite folder in sorted order and read its language prompt once.
    found: list[TaskFileInfo] = []                                # discovered task file records across all requested suites
    for suite in suites:                                          # preserve caller's suite ordering
        suite_dir = root_path / suite                             # expected layout: <root>/<suite>/*_demo.hdf5
        if not suite_dir.is_dir():                                # guide user to keeper.download if suite folder is missing
            raise FileNotFoundError(f"missing LIBERO suite directory: {suite_dir} "
                                    f"(download with `uv run python -m keeper.download --suites {suite} --out {root_path}`)")
        files = sorted(p for p in suite_dir.iterdir() if p.is_file() and p.suffix == ".hdf5")  # deterministic task ordering
        if not files:                                             # empty suite folder indicates incomplete download
            raise FileNotFoundError(f"no .hdf5 files found in {suite_dir}")
        if max_tasks is not None:                                 # optionally cap tasks per suite for fast smoke tests
            files = files[:max_tasks]                             # keep first max_tasks sorted files
        for path in files:                                        # open each file briefly just to read its prompt metadata
            with h5py.File(path, "r") as f:                       # read-only handle closed immediately after prompt lookup
                prompt = parse_task_prompt(path, f)               # prefer problem_info JSON; fall back to filename
            rel_path = path.relative_to(root_path).as_posix()     # POSIX relative path for cross-OS SSD portability
            found.append(TaskFileInfo(                            # record discovered task descriptor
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
    # Read and validate each requested proprioception channel as a 2D float32 time series.
    available = sorted(obs_group.keys())                          # snapshot available keys for clear KeyError diagnostics
    parts: dict[str, np.ndarray] = {}                             # {proprio_key: (T, d_k) float32} in raw physical units
    for key in proprio_keys:                                      # preserve requested key order
        if key not in obs_group:                                  # never silently zero-fill missing proprioception fields
            raise KeyError(f"missing proprioception key {key!r} in HDF5 obs group; available keys: {available}")
        raw = obs_group[key][()] if indices is None else obs_group[key][indices]  # full episode or fancy-indexed step subset
        arr = np.asarray(raw, dtype=np.float32)                   # standardize float64/float32 HDF5 storage to float32
        if arr.ndim == 1:                                         # promote scalar per-step series (T,) to (T, 1)
            arr = arr[:, None]                                    # (T,) -> (T, 1) so concat_proprio sees uniform 2D arrays
        if arr.ndim != 2:                                         # reject image-like or malformed multi-dimensional fields
            raise ValueError(f"expected 2D proprio array for {key!r}, got shape {tuple(arr.shape)}")
        parts[key] = arr                                          # (T, d_k) float32 raw physical proprioception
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
    # Resolve suite/task identity and read trajectory arrays from the HDF5 demo group.
    path = Path(hdf5_path)                                        # accept str or Path
    resolved_suite = suite or path.parent.name                    # infer suite name from parent folder when omitted
    task = task_name_from_path(path)                              # canonical task name without "_demo"
    with h5py.File(path, "r") as f:                               # open single-shot read-only HDF5 handle
        if "data" not in f or demo_key not in f["data"]:          # fail loudly if demo key does not exist
            raise KeyError(f"{path}: demo {demo_key!r} not found under 'data'")
        prompt = parse_task_prompt(path, f)                       # natural-language instruction for this task
        grp = f["data"][demo_key]                                 # HDF5 group holding this demonstration
        obs = grp["obs"]                                          # subgroup holding cameras and proprioception arrays

        actions = np.asarray(grp["actions"][()], dtype=np.float32)         # (T, 7) raw OSC_POSE env commands in [-1, 1]
        t = actions.shape[0]                                               # episode length in raw control steps
        proprio_parts = extract_proprio_parts(obs, proprio_keys)           # {key: (T, d_k) float32} in raw physical units
        proprio = concat_proprio(proprio_parts, proprio_keys)              # (T, d_prop) float32 concatenated proprio vector
        dones = np.asarray(grp["dones"][()], dtype=bool) if "dones" in grp else np.zeros((t,), dtype=bool)  # (T,) termination flags
        rewards = np.asarray(grp["rewards"][()], dtype=np.float32) if "rewards" in grp else np.zeros((t,), dtype=np.float32)  # (T,) sparse rewards
        extra: dict[str, Any] = {}                                         # source-specific fields (e.g. MuJoCo sim states)
        if "states" in grp:                                                # saved MuJoCo qpos/qvel states for deterministic replay
            extra["states"] = np.asarray(grp["states"][()], dtype=np.float64)  # (T, d_state) float64 MuJoCo physics precision

        # Optionally load camera RGB streams, correct OpenGL inversion, and stack along the camera axis.
        rgb: np.ndarray | None = None                                      # stays None when caller skips pixel loading
        if load_rgb:                                                       # read raw camera frames only when requested
            cam_arrays = []                                                # list of (T, H, W, 3) uint8 arrays per camera
            for cam in cameras:                                            # iterate in caller's camera order
                h5_key = CAMERA_HDF5_KEYS[cam]                             # map logical camera name to LIBERO HDF5 key
                if h5_key not in obs:                                      # fail loudly if expected camera stream is absent
                    raise KeyError(f"{path}/{demo_key}: missing camera key {h5_key!r}; available: {sorted(obs.keys())}")
                frames = np.asarray(obs[h5_key][()], dtype=np.uint8)       # (T, H, W, 3) uint8 raw OpenGL orientation
                cam_arrays.append(orient_libero_frame(frames, flip_vertical=flip_vertical))  # flip upright & un-mirrored
            rgb = np.stack(cam_arrays, axis=1)                             # (T, n_cam, H, W, 3) uint8 upright

    # Package metadata and loaded trajectory arrays into the canonical EpisodeData record.
    meta = EpisodeMeta(                                           # portable episode descriptor for caches and datasets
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
    return EpisodeData(                                           # full in-memory episode bundle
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

    name: str = "libero"                                          # plugin identifier matching keeper/data/sources/libero/
    control_hz: float = LIBERO_HZ                                 # native LIBERO simulation/control frequency in Hz
    all_proprio_keys: tuple[str, ...] = DEFAULT_PROPRIO_KEYS      # full set of LIBERO proprio keys for cache/stats schemas

    def __init__(self, cfg: LiberoDataConfig | Mapping[str, Any]):
        """Validate ``cfg``, resolve portable root path, and initialize empty per-worker handle cache."""
        if not isinstance(cfg, LiberoDataConfig):                 # validate plain dict / DictConfig strictly against schema
            cfg = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(LiberoDataConfig), dict(cfg)))  # unknown keys raise
        self.cfg: LiberoDataConfig = cfg                          # typed, validated LIBERO data config
        self.root = resolve_data_path(cfg.root, ENV_DATA_ROOT, "data/libero")  # resolve config path / env var / repo fallback
        self._handles: dict[Path, h5py.File] = {}                 # lazily opened per worker; cleared on pickle

    def cache_attrs(self) -> dict[str, Any]:
        """Source-specific cache validity metadata written into cached token HDF5 files."""
        return {"flip_vertical": bool(self.cfg.flip_vertical)}    # invalidate visual token cache if orientation flag changes

    def _open(self, path: Path) -> h5py.File:
        """Return a per-worker cached read-only ``h5py.File`` handle for ``path``."""
        handle = self._handles.get(path)                          # reuse open file handle to avoid repeated HDF5 open/close overhead
        if handle is None or not handle.id.valid:                 # open on first access or if handle was previously closed
            handle = h5py.File(path, "r")                         # read-only HDF5 handle private to this worker process
            self._handles[path] = handle                          # cache for subsequent window reads from the same task file
        return handle

    def close(self) -> None:
        """Close any open LIBERO HDF5 file handles held by this worker."""
        for h in self._handles.values():                          # iterate over every cached file handle
            if h.id.valid:                                        # guard against double-closing an already closed handle
                h.close()                                         # release OS file descriptor and HDF5 lock
        self._handles.clear()                                     # empty cache so future reads re-open cleanly

    def __getstate__(self) -> dict[str, Any]:
        """Drop unpicklable HDF5 handles before spawning DataLoader workers."""
        state = self.__dict__.copy()                              # shallow copy avoids mutating the parent process's handles
        state["_handles"] = {}                                    # h5py.File cannot cross fork/spawn; each worker opens lazily
        return state

    def discover_episodes(
        self,
        subsets: Sequence[str] | None = None,
        *,
        max_tasks: int | None = None,
        max_episodes_per_task: int | None = None,
    ) -> list[EpisodeMeta]:
        """Discover LIBERO demos under ``subsets`` (defaults to ``cfg.suites``) without loading RGB frames."""
        # Resolve effective suite list and optional task/episode caps from args or config.
        active_suites = list(self.cfg.suites) if subsets is None else list(subsets)  # default to configured training suites
        task_cap = self.cfg.max_tasks if max_tasks is None else max_tasks            # optional per-suite task cap
        ep_cap = self.cfg.max_episodes_per_task if max_episodes_per_task is None else max_episodes_per_task  # per-task demo cap

        # Scan HDF5 headers only (dataset shapes, not pixels) to build lightweight EpisodeMeta records.
        task_files = discover_task_files(self.root, active_suites, max_tasks=task_cap)  # sorted task HDF5 files + prompts
        episodes: list[EpisodeMeta] = []                                                # collected episode metadata records
        for info in task_files:                                                         # inspect each task's demo_* groups
            with h5py.File(info.path, "r") as f:                                        # short-lived handle; closed after metadata scan
                demos = list_demo_keys(f)                                               # numerically sorted demo_0, demo_1, ...
                if ep_cap is not None:                                                  # optionally cap demonstrations per task
                    demos = demos[:ep_cap]                                              # retain first ep_cap demos deterministically
                for dk in demos:                                                        # record one EpisodeMeta per demonstration
                    raw_len = int(f["data"][dk]["actions"].shape[0])                    # read step count from HDF5 header without loading data
                    episodes.append(EpisodeMeta(                                        # portable metadata used by datasets & token cache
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
        # Partition training suites per task with deterministic BLAKE2b seeds and add held-out val suites.
        train_all = self.discover_episodes(subsets=self.cfg.suites)  # all demos in configured training suites
        train_eps, heldout_eps = split_episodes_by_task(             # deterministic per-task train/val split
            train_all,
            val_fraction=self.cfg.val_fraction,
            seed=self.cfg.val_split_seed,
        )
        val_splits: dict[str, list[EpisodeMeta]] = {}                # named validation splits evaluated separately
        if heldout_eps:                                              # include in-distribution holdout only when val_fraction > 0
            val_splits["train_heldout"] = heldout_eps                # held-out episodes from the training suites
        for vs in self.cfg.val_suites:                               # discover each completely held-out evaluation suite
            val_splits[vs] = self.discover_episodes(subsets=[vs])    # each val suite becomes its own reported metric group
        return train_eps, val_splits

    def _demo_group(self, ep: EpisodeMeta) -> h5py.Group:
        """Open ``ep``'s HDF5 file lazily and return its ``data/<episode_id>`` group."""
        path = Path(ep.locator) if ep.locator is not None else self.root / Path(*ep.source_rel_path.split("/"))  # portable path fallback
        return self._open(path)["data"][ep.episode_id]            # look up demo group using worker's cached file handle

    def read_actions(self, ep: EpisodeMeta, indices: np.ndarray | None = None) -> np.ndarray:
        """Read raw 7-D ``OSC_POSE`` actions ``(len, 7)`` float32 for ``ep``."""
        grp = self._demo_group(ep)                                # cached HDF5 handle -> data/<demo_k>
        raw = grp["actions"][()] if indices is None else grp["actions"][indices]  # full episode or selected window steps
        return np.asarray(raw, dtype=np.float32)                  # (len, 7) float32 raw env actions in [-1, 1]

    def read_proprio(
        self,
        ep: EpisodeMeta,
        proprio_keys: Sequence[str],
        indices: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Read requested LIBERO proprioception arrays as ``{key: (len, d_k) float32}``."""
        obs_grp = self._demo_group(ep)["obs"]                     # HDF5 obs subgroup holding proprioception streams
        return extract_proprio_parts(obs_grp, proprio_keys, indices=indices)  # {key: (len, d_k) float32} raw physical units

    def read_rgb(
        self,
        ep: EpisodeMeta,
        cameras: Sequence[str],
        indices: np.ndarray | None = None,
    ) -> np.ndarray:
        """Read upright, un-mirrored RGB frames ``(len, n_cam, H, W, 3)`` uint8."""
        # Read each camera's raw OpenGL frames, flip vertically to upright, and stack along axis 1.
        obs_grp = self._demo_group(ep)["obs"]                     # HDF5 obs subgroup holding camera streams
        cam_arrays = []                                           # list of upright (len, H, W, 3) uint8 arrays
        for cam in cameras:                                       # preserve caller's camera ordering
            if cam not in CAMERA_HDF5_KEYS:                       # fail loudly on unknown camera name
                raise KeyError(f"unknown LIBERO camera {cam!r}; expected one of {tuple(CAMERA_HDF5_KEYS)}")
            h5_key = CAMERA_HDF5_KEYS[cam]                        # logical camera name -> LIBERO HDF5 dataset key
            if h5_key not in obs_grp:                             # fail loudly if camera stream is missing from HDF5
                raise KeyError(f"{ep.source_rel_path}/{ep.episode_id}: missing camera key {h5_key!r}")
            raw = obs_grp[h5_key][()] if indices is None else obs_grp[h5_key][indices]  # full episode or window indices
            frames = np.asarray(raw, dtype=np.uint8)              # (len, H, W, 3) uint8 raw OpenGL bottom-row-first
            cam_arrays.append(orient_libero_frame(frames, flip_vertical=self.cfg.flip_vertical))  # vertical flip -> upright
        return np.stack(cam_arrays, axis=1)                       # (len, n_cam, H, W, 3) uint8 upright, un-mirrored

    def read_episode(
        self,
        ep: EpisodeMeta,
        *,
        cameras: Sequence[str] | None = None,
        proprio_keys: Sequence[str] | None = None,
        load_rgb: bool = True,
    ) -> EpisodeData:
        """Read one full LIBERO demonstration into an ``EpisodeData`` record."""
        path = Path(ep.locator) if ep.locator is not None else self.root / Path(*ep.source_rel_path.split("/"))  # resolve local HDF5 path
        return read_demo(                                         # delegate full-episode reading to pure HDF5 helper
            path,
            ep.episode_id,
            suite=ep.subset,
            cameras=self.cfg.cameras if cameras is None else cameras,
            proprio_keys=self.cfg.proprio_keys if proprio_keys is None else proprio_keys,
            flip_vertical=self.cfg.flip_vertical,
            load_rgb=load_rgb,
        )
