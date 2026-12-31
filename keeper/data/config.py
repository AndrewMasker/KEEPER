"""Typed, torch-free configuration dataclass for the LIBERO data pipeline (keeper/data/).

Kept strictly ``torch``-free so Hydra schemas register and validate without
importing PyTorch or HuggingFace transformers (see AGENTS.md).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Optional

LIBERO_SUITES = (
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_10",
    "libero_90",
)                                                                         # canonical LIBERO benchmark suite names
TARGET_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")  # the 4 Stage-2/3 target suites (40 tasks)

# Logical camera names -> HDF5 dataset keys inside each demo's `obs/` group.
CAMERA_HDF5_KEYS: dict[str, str] = {
    "agentview": "agentview_rgb",                                         # 3rd-person workspace camera
    "eye_in_hand": "eye_in_hand_rgb",                                     # Franka Panda wrist camera
}
DEFAULT_CAMERAS = ("agentview", "eye_in_hand")                            # 2 cameras -> 2 x 64 = 128 SmolVLM tokens

# All standard LIBERO proprioception arrays inside `obs/` and their widths.
PROPRIO_DIMS: dict[str, int] = {
    "ee_pos": 3,                                                          # end-effector position (x, y, z) in meters
    "ee_ori": 3,                                                          # end-effector orientation (axis-angle) in radians
    "gripper_states": 2,                                                  # left/right finger positions in meters
    "joint_states": 7,                                                    # 7-DoF Franka Panda joint angles in radians
}
DEFAULT_PROPRIO_KEYS = ("ee_pos", "ee_ori", "gripper_states", "joint_states")  # all 4 fields = 15-D total

ENV_DATA_ROOT = "KEEPER_DATA_ROOT"                                        # optional env var for portable external-SSD data path
ENV_CACHE_DIR = "KEEPER_CACHE_DIR"                                        # optional env var for portable external-SSD cache path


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
class LiberoDataConfig:
    """Settings for loading LIBERO HDF5 trajectories and optional cached SmolVLM visual tokens."""

    name: str = "libero"
    root: str = "data/libero"                                             # folder holding <suite>/*_demo.hdf5 (or SSD mount)
    suites: list[str] = field(default_factory=lambda: ["libero_90"])      # training suite(s)
    val_suites: list[str] = field(default_factory=lambda: ["libero_10"])  # held-out val suite(s); empty -> per-task val_fraction split
    val_fraction: float = 0.0                                             # fraction of demos per task held out when val_suites is empty
    use_cache: bool = False                                               # False: read raw RGB frames; True: read cached SmolVLM tokens
    cache: str = "data/cache/smolvlm256m"                                 # offline token cache folder + stats.json
    cache_stride: int = 1                                                 # frame stride of cached tokens (1 = every frame, any window start)
    cameras: list[str] = field(default_factory=lambda: list(DEFAULT_CAMERAS))
    proprio_keys: list[str] = field(default_factory=lambda: list(DEFAULT_PROPRIO_KEYS))
    action_dim: int = 7                                                   # LIBERO OSC_POSE: [dx, dy, dz, ax, ay, az, gripper]
    frameskip: int = 4                                                    # env steps per chunk (0.2 s at 20 Hz, uniform across P and pi)
    filter_noops: bool = False                                            # False: true 20 Hz for WM; True: drop teleop pause steps (e.g. policy)
    noop_eps: float = 1e-4                                                # max abs delta threshold for no-op detection
    flip_vertical: bool = True                                            # MuJoCo OpenGL renders bottom-row-first -> upright, un-mirrored
    max_tasks: Optional[int] = None                                       # cap tasks per suite (smoke tests)
    max_demos_per_task: Optional[int] = None                              # cap demos per task (low-data ablations / smoke tests)

    @property
    def proprio_dim(self) -> int:
        """Total concatenated proprioception width for the configured ``proprio_keys``."""
        return sum(PROPRIO_DIMS[k] for k in self.proprio_keys)

    def __post_init__(self) -> None:
        """Reject invalid suites, cameras, proprio keys, strides, or caps at construction."""
        if not self.suites:
            raise ValueError("data.suites must contain at least one suite")
        for s in (*self.suites, *self.val_suites):
            if s not in LIBERO_SUITES:
                raise ValueError(f"unknown LIBERO suite {s!r}; expected one of {LIBERO_SUITES}")
        if not 0.0 <= self.val_fraction < 1.0:
            raise ValueError(f"data.val_fraction must be in [0, 1); got {self.val_fraction}")
        if not self.cameras:
            raise ValueError("data.cameras must contain at least one camera")
        for c in self.cameras:
            if c not in CAMERA_HDF5_KEYS:
                raise ValueError(f"unknown camera {c!r}; expected one of {tuple(CAMERA_HDF5_KEYS)}")
        if len(set(self.cameras)) != len(self.cameras):
            raise ValueError(f"data.cameras must not contain duplicates; got {self.cameras!r}")
        if not self.proprio_keys:
            raise ValueError("data.proprio_keys must contain at least one proprioception field")
        for k in self.proprio_keys:
            if k not in PROPRIO_DIMS:
                raise ValueError(f"unknown proprio key {k!r}; expected one of {tuple(PROPRIO_DIMS)}")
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
        if self.max_demos_per_task is not None and self.max_demos_per_task < 1:
            raise ValueError(f"data.max_demos_per_task must be >= 1 or None; got {self.max_demos_per_task}")
