"""Lazy-imported LIBERO MuJoCo environment wrapper implementing ``ManipEnv``.

MuJoCo, robosuite, and ``libero`` are imported strictly inside ``LiberoEnv``
methods so offline CPU tests and data tools never touch OpenGL or MuJoCo
(see AGENTS.md).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from keeper.data.sources.libero.config import DEFAULT_CAMERAS, DEFAULT_PROPRIO_KEYS, LIBERO_HZ
from keeper.data.sources.libero.replay import _ensure_libero_config
from keeper.data.sources.libero.source import orient_libero_frame

_ENV_CAM_KEYS: dict[str, str] = {                                     # canonical KEEPER camera name -> robosuite obs key
    "agentview": "agentview_image",                                   # fixed third-person workspace camera
    "eye_in_hand": "robot0_eye_in_hand_image",                        # wrist-mounted camera moving with the gripper
}


def _extract_libero_obs(
    raw: dict[str, Any],
    cameras: Sequence[str],
    proprio_keys: Sequence[str],
    *,
    flip_vertical: bool,
) -> dict[str, Any]:
    """Convert raw robosuite/LIBERO observation dict into canonical upright ``{rgb, proprio}``."""
    # Extract requested RGB cameras and flip vertically when OpenGL renders upside-down.
    rgb: dict[str, np.ndarray] = {}                                   # canonical camera name -> upright (H, W, 3) uint8
    for cam in cameras:                                               # iterate in caller's camera order
        key = _ENV_CAM_KEYS[cam]                                      # look up robosuite's raw observation key
        frame = np.asarray(raw[key], dtype=np.uint8)                  # (H, W, 3) uint8 RGB image in [0, 255]
        rgb[cam] = orient_libero_frame(frame, flip_vertical=flip_vertical)  # undo MuJoCo/OpenGL y-axis flip if needed

    # Extract proprioception fields in physical units matching the LIBERO dataset source.
    proprio: dict[str, np.ndarray] = {}                               # canonical proprio key -> 1D float32 array
    for k in proprio_keys:                                            # iterate in caller's proprio key order
        if k == "ee_pos":                                             # end-effector 3D Cartesian position (meters)
            proprio[k] = np.asarray(raw["robot0_eef_pos"], dtype=np.float32)  # (3,) world-frame XYZ
        elif k == "ee_ori":                                           # end-effector 3D orientation as axis-angle (radians)
            # Convert robosuite's unit quaternion [x, y, z, w] into a 3-vector axis-angle (axis * theta).
            if "robot0_eef_quat" in raw:                              # robosuite exposes orientation as a 4D quaternion
                q = np.asarray(raw["robot0_eef_quat"], dtype=np.float64)  # (4,) [x, y, z, w] in fp64 for trig accuracy
                v = q[:3]                                             # (3,) imaginary vector part = sin(theta/2) * axis
                norm_v = float(np.linalg.norm(v))                     # ||v|| = |sin(theta/2)|
                if norm_v < 1e-8:                                     # near-identity rotation: avoid 0/0 division
                    aa = np.zeros(3, dtype=np.float32)                # (3,) zero rotation vector
                else:
                    angle = 2.0 * np.arctan2(norm_v, float(q[3]))     # theta = 2 * atan2(||v||, w) in radians
                    aa = (v / norm_v * angle).astype(np.float32)      # (3,) unit axis scaled by angle, cast to fp32
                proprio[k] = aa                                       # store (3,) axis-angle vector
            else:
                proprio[k] = np.zeros(3, dtype=np.float32)            # fallback zero orientation if env omits quaternion
        elif k == "gripper_states":                                   # parallel-jaw gripper finger positions (meters)
            proprio[k] = np.asarray(raw["robot0_gripper_qpos"], dtype=np.float32)  # (2,) left/right finger qpos
        elif k == "joint_states":                                     # arm joint angles (radians)
            proprio[k] = np.asarray(raw["robot0_joint_pos"], dtype=np.float32)     # (7,) Panda arm joint positions
        else:
            raise KeyError(f"unsupported LIBERO proprio key {k!r}")   # fail loudly on unknown proprio field
    return {"rgb": rgb, "proprio": proprio}


def list_libero_tasks(suite: str) -> list[tuple[int, str, str]]:
    """Return ``[(task_idx, task_name, prompt), ...]`` for LIBERO benchmark ``suite``."""
    _ensure_libero_config()                                           # create ~/.libero/config.yaml so LIBERO never prompts
    from libero.libero import benchmark                               # lazy: MuJoCo / LIBERO only on demand

    bench_dict = benchmark.get_benchmark_dict()                       # map suite name -> Benchmark class
    if suite not in bench_dict:                                       # fail loudly on typo or unknown benchmark name
        raise KeyError(f"unknown LIBERO benchmark suite {suite!r}; available: {sorted(bench_dict)}")
    task_suite = bench_dict[suite]()                                  # instantiate suite metadata container
    out: list[tuple[int, str, str]] = []                              # list of (task_idx, task_name, language_prompt)
    for i in range(task_suite.get_num_tasks()):                       # enumerate all benchmark tasks in canonical order
        t = task_suite.get_task(i)                                    # task descriptor with .name and .language
        out.append((i, str(t.name), str(t.language)))                 # normalize fields to plain Python str
    return out


class LiberoEnv:
    """Offscreen MuJoCo LIBERO environment implementing ``ManipEnv``."""

    def __init__(
        self,
        suite: str,
        task_idx: int,
        *,
        cameras: Sequence[str] = DEFAULT_CAMERAS,
        proprio_keys: Sequence[str] = DEFAULT_PROPRIO_KEYS,
        render_size: int = 256,
        flip_vertical: bool = True,
    ):
        """Construct an ``OffScreenRenderEnv`` for ``(suite, task_idx)``."""
        # Lazy-import LIBERO and MuJoCo so offline CPU tests and data tools never initialize OpenGL.
        _ensure_libero_config()                                       # ensure non-interactive ~/.libero/config.yaml exists
        from libero.libero import benchmark, get_libero_path          # lazy: keeps offline CPU tests MuJoCo-free
        from libero.libero.envs import OffScreenRenderEnv             # headless EGL/OSMesa robosuite wrapper

        # Resolve benchmark suite, task metadata, and pre-recorded benchmark initial states.
        bench_dict = benchmark.get_benchmark_dict()                   # registry of available LIBERO suites
        if suite not in bench_dict:                                   # reject unknown suite names loudly
            raise KeyError(f"unknown LIBERO suite {suite!r}")
        self._suite = bench_dict[suite]()                             # instantiate benchmark suite object
        task_obj = self._suite.get_task(task_idx)                     # fetch BDDL and language spec for task_idx
        self.suite_name = suite                                       # e.g. "libero_spatial" or "libero_90"
        self.task_idx = int(task_idx)                                 # 0-based index within the benchmark suite
        self.task = str(task_obj.name)                                # unique snake_case task identifier
        self.prompt = str(task_obj.language)                          # natural-language goal instruction for VLM/policy
        self.cameras = tuple(cameras)                                 # immutable camera order matching model expectations
        self.proprio_keys = tuple(proprio_keys)                       # immutable proprio key order matching stats/model
        self.control_hz = LIBERO_HZ                                   # simulator control rate recorded on saved rollouts
        self._flip_vertical = flip_vertical                           # whether to vertically flip OpenGL renders upright
        self._init_states = self._suite.get_task_init_states(task_idx)  # benchmark MuJoCo state vectors for reproducible resets

        # Build the headless MuJoCo renderer from the task's BDDL scene specification.
        bddl_path = Path(get_libero_path("bddl_files")) / task_obj.problem_folder / task_obj.bddl_file  # scene definition file
        self._env = OffScreenRenderEnv(                               # allocate headless robosuite MuJoCo simulator
            bddl_file_name=str(bddl_path),                            # task scene, objects, and goal predicates
            camera_heights=render_size,                               # offscreen render height in pixels
            camera_widths=render_size,                                # offscreen render width in pixels
        )

    def reset(self, *, init_state_idx: int | None = None) -> dict[str, Any]:
        """Reset env (optionally applying LIBERO's benchmark init state ``init_state_idx``) -> upright obs dict."""
        raw = self._env.reset()                                         # reset simulator to a fresh initial episode state
        if init_state_idx is not None and len(self._init_states) > 0:   # apply fixed benchmark init state for fair comparison
            raw = self._env.set_init_state(self._init_states[init_state_idx % len(self._init_states)])  # wrap modulo available init states
        return _extract_libero_obs(raw, self.cameras, self.proprio_keys, flip_vertical=self._flip_vertical)  # canonical upright obs

    def step(self, action: np.ndarray) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        """Execute one 7-D ``OSC_POSE`` action -> ``(obs, reward, done, info)``."""
        raw, reward, done, info = self._env.step(np.asarray(action, dtype=np.float64).tolist())  # robosuite expects fp64 list of 7 OSC_POSE cmds
        obs = _extract_libero_obs(raw, self.cameras, self.proprio_keys, flip_vertical=self._flip_vertical)  # convert raw obs to canonical upright dict
        return obs, float(reward), bool(done), dict(info)             # normalize scalar/dict types across wrappers

    def check_success(self) -> bool:
        """True if LIBERO's task goal predicate is currently satisfied."""
        return bool(self._env.check_success())                        # evaluate BDDL goal condition in MuJoCo

    def close(self) -> None:
        """Close the MuJoCo environment cleanly."""
        self._env.close()                                             # release MuJoCo physics and OpenGL context


def list_tasks(suite: str) -> list[tuple[int, str, str]]:
    """Generic registry hook returning ``[(task_idx, task_name, prompt), ...]`` for ``suite``."""
    return list_libero_tasks(suite)                                   # expose standard env hook name for keeper/registry.py


def make_env(cfg: Any) -> LiberoEnv:
    """Factory entry point for ``keeper/registry.py``: build ``LiberoEnv`` from a config dict."""
    return LiberoEnv(                                                 # unpack generic suite config dict into LiberoEnv
        suite=str(cfg["suite"]),                                      # benchmark suite name
        task_idx=int(cfg["task_idx"]),                                # task index inside the suite
        cameras=cfg.get("cameras", DEFAULT_CAMERAS),                  # cameras requested by the agent
        proprio_keys=cfg.get("proprio_keys", DEFAULT_PROPRIO_KEYS),   # proprio fields requested by the agent
        render_size=int(cfg.get("render_size", 256)),                 # square offscreen render resolution (px)
        flip_vertical=bool(cfg.get("flip_vertical", True)),           # upright orientation toggle for OpenGL frames
    )
