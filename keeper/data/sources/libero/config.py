"""Typed, torch-free configuration dataclass and constants for the LIBERO data source.

Kept strictly ``torch``-free (and free of ``h5py`` / simulator imports) so
Hydra schemas register and validate without importing PyTorch or dataset
dependencies (see AGENTS.md).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from keeper.data.config import BaseDataConfig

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
LIBERO_HZ = 20.0                                                          # LIBERO control rate in Hz


@dataclass
class LiberoDataConfig(BaseDataConfig):
    """Settings for loading LIBERO HDF5 trajectories and optional cached SmolVLM visual tokens."""

    name: str = "libero"
    root: str = "data/libero"                                             # folder holding <suite>/*_demo.hdf5 (or SSD mount)
    suites: list[str] = field(default_factory=lambda: ["libero_90"])      # training suite(s)
    val_suites: list[str] = field(default_factory=lambda: ["libero_10"])  # held-out val suite(s) (each becomes a named val split)
    cameras: list[str] = field(default_factory=lambda: list(DEFAULT_CAMERAS))
    proprio_keys: list[str] = field(default_factory=lambda: list(DEFAULT_PROPRIO_KEYS))
    action_dim: int = 7                                                   # LIBERO OSC_POSE: [dx, dy, dz, ax, ay, az, gripper]
    flip_vertical: bool = True                                            # MuJoCo OpenGL renders bottom-row-first -> upright, un-mirrored

    @property
    def proprio_dim(self) -> int:
        """Total concatenated proprioception width for the configured ``proprio_keys``."""
        return sum(PROPRIO_DIMS[k] for k in self.proprio_keys)

    def __post_init__(self) -> None:
        """Reject unknown LIBERO suites, overlapping train/val suites, or unknown cameras/proprio keys."""
        super().__post_init__()
        if self.name != "libero":
            raise ValueError(f"LiberoDataConfig.name must be 'libero'; got {self.name!r}")
        if not self.suites:
            raise ValueError("data.suites must contain at least one suite")
        for s in (*self.suites, *self.val_suites):
            if s not in LIBERO_SUITES:
                raise ValueError(f"unknown LIBERO suite {s!r}; expected one of {LIBERO_SUITES}")
        if len(set(self.suites)) != len(self.suites):
            raise ValueError(f"data.suites must not contain duplicates; got {self.suites!r}")
        if len(set(self.val_suites)) != len(self.val_suites):
            raise ValueError(f"data.val_suites must not contain duplicates; got {self.val_suites!r}")
        overlap = sorted(set(self.suites) & set(self.val_suites))
        if overlap:                                                       # prevent accidental train/val suite leakage
            raise ValueError(f"suite(s) {overlap} appear in both data.suites and data.val_suites; "
                             f"use data.val_fraction for within-suite random holdout")
        for c in self.cameras:
            if c not in CAMERA_HDF5_KEYS:
                raise ValueError(f"unknown camera {c!r}; expected one of {tuple(CAMERA_HDF5_KEYS)}")
        for k in self.proprio_keys:
            if k not in PROPRIO_DIMS:
                raise ValueError(f"unknown proprio key {k!r}; expected one of {tuple(PROPRIO_DIMS)}")
