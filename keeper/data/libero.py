"""Pure HDF5/NumPy reader for standard LIBERO demonstration files.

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
un-mirrored (left stays left, text reads forwards for SmolVLM). The exact same
helper must be applied to live MuJoCo frames during evaluation and replay.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import re

import h5py
import numpy as np

from keeper.data.config import CAMERA_HDF5_KEYS, DEFAULT_CAMERAS, DEFAULT_PROPRIO_KEYS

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


@dataclass
class DemoData:
    """One demonstration loaded from a LIBERO HDF5 file."""

    suite: str
    task: str
    demo: str                                                     # e.g. "demo_0"
    prompt: str                                                   # natural-language task instruction
    actions: np.ndarray                                           # (T, 7) float32 raw OSC_POSE actions in [-1, 1]
    proprio: np.ndarray                                           # (T, d_prop) float32 concatenated requested proprio
    proprio_parts: dict[str, np.ndarray]                          # raw per-field float32 arrays keyed by proprio_keys
    dones: np.ndarray                                             # (T,) bool
    rewards: np.ndarray                                           # (T,) float32
    rgb: np.ndarray | None = None                                 # (T, n_cam, H, W, 3) uint8 upright RGB if loaded
    states: np.ndarray | None = None                              # (T, d_state) float64 MuJoCo sim states if present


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


def detect_noop_steps(actions: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Return a ``(T,)`` boolean mask marking teleoperation no-op steps in ``actions``.

    A transition is a no-op when:
    1. Every non-gripper delta ``actions[t, :-1]`` has ``|a| < eps``, AND
    2. Either ``t == 0`` (initial settling frame) or the gripper command
       ``actions[t, -1]`` is unchanged from ``actions[t - 1, -1]``.

    Steps where the arm is stationary while opening/closing the gripper are
    **kept** (never treated as no-ops).
    """
    if actions.ndim != 2 or actions.shape[1] < 2:
        raise ValueError(f"expected 2D actions (T, action_dim >= 2), got shape {tuple(actions.shape)}")
    t = actions.shape[0]
    if t == 0:
        return np.zeros((0,), dtype=bool)
    arm_still = np.max(np.abs(actions[:, :-1]), axis=-1) < eps    # (T,): near-zero translation & rotation delta
    gripper_same = np.ones((t,), dtype=bool)                      # step 0 has no previous gripper command
    if t > 1:
        gripper_same[1:] = np.abs(actions[1:, -1] - actions[:-1, -1]) < eps
    return arm_still & gripper_same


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


def extract_proprio_parts(obs_group: h5py.Group, proprio_keys: Sequence[str]) -> dict[str, np.ndarray]:
    """Read each requested proprioception field from ``obs_group`` as ``(T, d)`` float32, failing loudly if missing."""
    available = sorted(obs_group.keys())
    parts: dict[str, np.ndarray] = {}
    for key in proprio_keys:
        if key not in obs_group:
            raise KeyError(f"missing proprioception key {key!r} in HDF5 obs group; available keys: {available}")
        arr = np.asarray(obs_group[key][()], dtype=np.float32)
        if arr.ndim == 1:                                         # promote scalar per-step series to (T, 1)
            arr = arr[:, None]
        if arr.ndim != 2:
            raise ValueError(f"expected 2D proprio array for {key!r}, got shape {tuple(arr.shape)}")
        parts[key] = arr
    return parts


def concat_proprio(parts: dict[str, np.ndarray], proprio_keys: Sequence[str]) -> np.ndarray:
    """Concatenate per-field proprio arrays in exact ``proprio_keys`` order -> ``(T, d_prop)`` float32."""
    if not proprio_keys:
        raise ValueError("proprio_keys must be non-empty")
    return np.concatenate([parts[k] for k in proprio_keys], axis=-1).astype(np.float32, copy=False)


def read_demo(
    hdf5_path: str | Path,
    demo_key: str,
    *,
    suite: str = "",
    cameras: Sequence[str] = DEFAULT_CAMERAS,
    proprio_keys: Sequence[str] = DEFAULT_PROPRIO_KEYS,
    flip_vertical: bool = True,
    load_rgb: bool = True,
) -> DemoData:
    """Read one full demonstration from a LIBERO HDF5 file."""
    path = Path(hdf5_path)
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
        states = np.asarray(grp["states"][()], dtype=np.float64) if "states" in grp else None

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

    return DemoData(
        suite=suite or path.parent.name,
        task=task_name_from_path(path),
        demo=demo_key,
        prompt=prompt,
        actions=actions,
        proprio=proprio,
        proprio_parts=proprio_parts,
        dones=dones,
        rewards=rewards,
        rgb=rgb,
        states=states,
    )
