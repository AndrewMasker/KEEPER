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

_ENV_CAM_KEYS: dict[str, str] = {
    "agentview": "agentview_image",
    "eye_in_hand": "robot0_eye_in_hand_image",
}


def _extract_libero_obs(
    raw: dict[str, Any],
    cameras: Sequence[str],
    proprio_keys: Sequence[str],
    *,
    flip_vertical: bool,
) -> dict[str, Any]:
    """Convert raw robosuite/LIBERO observation dict into canonical upright ``{rgb, proprio}``."""
    rgb: dict[str, np.ndarray] = {}
    for cam in cameras:
        key = _ENV_CAM_KEYS[cam]
        frame = np.asarray(raw[key], dtype=np.uint8)
        rgb[cam] = orient_libero_frame(frame, flip_vertical=flip_vertical)

    proprio: dict[str, np.ndarray] = {}
    for k in proprio_keys:
        if k == "ee_pos":
            proprio[k] = np.asarray(raw["robot0_eef_pos"], dtype=np.float32)
        elif k == "ee_ori":
            # Prefer axis-angle if present; otherwise fall back to quaternion-derived 3-vector.
            if "robot0_eef_quat" in raw:
                q = np.asarray(raw["robot0_eef_quat"], dtype=np.float64)
                # robosuite quaternion is [x, y, z, w] -> axis-angle.
                v = q[:3]
                norm_v = float(np.linalg.norm(v))
                if norm_v < 1e-8:
                    aa = np.zeros(3, dtype=np.float32)
                else:
                    angle = 2.0 * np.arctan2(norm_v, float(q[3]))
                    aa = (v / norm_v * angle).astype(np.float32)
                proprio[k] = aa
            else:
                proprio[k] = np.zeros(3, dtype=np.float32)
        elif k == "gripper_states":
            proprio[k] = np.asarray(raw["robot0_gripper_qpos"], dtype=np.float32)
        elif k == "joint_states":
            proprio[k] = np.asarray(raw["robot0_joint_pos"], dtype=np.float32)
        else:
            raise KeyError(f"unsupported LIBERO proprio key {k!r}")
    return {"rgb": rgb, "proprio": proprio}


def list_libero_tasks(suite: str) -> list[tuple[int, str, str]]:
    """Return ``[(task_idx, task_name, prompt), ...]`` for LIBERO benchmark ``suite``."""
    _ensure_libero_config()
    from libero.libero import benchmark                               # lazy: MuJoCo / LIBERO only on demand

    bench_dict = benchmark.get_benchmark_dict()
    if suite not in bench_dict:
        raise KeyError(f"unknown LIBERO benchmark suite {suite!r}; available: {sorted(bench_dict)}")
    task_suite = bench_dict[suite]()
    out: list[tuple[int, str, str]] = []
    for i in range(task_suite.get_num_tasks()):
        t = task_suite.get_task(i)
        out.append((i, str(t.name), str(t.language)))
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
        _ensure_libero_config()
        from libero.libero import benchmark, get_libero_path          # lazy: keeps offline CPU tests MuJoCo-free
        from libero.libero.envs import OffScreenRenderEnv

        bench_dict = benchmark.get_benchmark_dict()
        if suite not in bench_dict:
            raise KeyError(f"unknown LIBERO suite {suite!r}")
        self._suite = bench_dict[suite]()
        task_obj = self._suite.get_task(task_idx)
        self.suite_name = suite
        self.task_idx = int(task_idx)
        self.task = str(task_obj.name)
        self.prompt = str(task_obj.language)
        self.cameras = tuple(cameras)
        self.proprio_keys = tuple(proprio_keys)
        self.control_hz = LIBERO_HZ
        self._flip_vertical = flip_vertical
        self._init_states = self._suite.get_task_init_states(task_idx)

        bddl_path = Path(get_libero_path("bddl_files")) / task_obj.problem_folder / task_obj.bddl_file
        self._env = OffScreenRenderEnv(
            bddl_file_name=str(bddl_path),
            camera_heights=render_size,
            camera_widths=render_size,
        )

    def reset(self, *, init_state_idx: int | None = None) -> dict[str, Any]:
        """Reset env (optionally applying LIBERO's benchmark init state ``init_state_idx``) -> upright obs dict."""
        raw = self._env.reset()
        if init_state_idx is not None and len(self._init_states) > 0:
            raw = self._env.set_init_state(self._init_states[init_state_idx % len(self._init_states)])
        return _extract_libero_obs(raw, self.cameras, self.proprio_keys, flip_vertical=self._flip_vertical)

    def step(self, action: np.ndarray) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        """Execute one 7-D ``OSC_POSE`` action -> ``(obs, reward, done, info)``."""
        raw, reward, done, info = self._env.step(np.asarray(action, dtype=np.float64).tolist())
        obs = _extract_libero_obs(raw, self.cameras, self.proprio_keys, flip_vertical=self._flip_vertical)
        return obs, float(reward), bool(done), dict(info)

    def check_success(self) -> bool:
        """True if LIBERO's task goal predicate is currently satisfied."""
        return bool(self._env.check_success())

    def close(self) -> None:
        """Close the MuJoCo environment cleanly."""
        self._env.close()


def list_tasks(suite: str) -> list[tuple[int, str, str]]:
    """Generic registry hook returning ``[(task_idx, task_name, prompt), ...]`` for ``suite``."""
    return list_libero_tasks(suite)


def make_env(cfg: Any) -> LiberoEnv:
    """Factory entry point for ``keeper/registry.py``: build ``LiberoEnv`` from a config dict."""
    return LiberoEnv(
        suite=str(cfg["suite"]),
        task_idx=int(cfg["task_idx"]),
        cameras=cfg.get("cameras", DEFAULT_CAMERAS),
        proprio_keys=cfg.get("proprio_keys", DEFAULT_PROPRIO_KEYS),
        render_size=int(cfg.get("render_size", 256)),
        flip_vertical=bool(cfg.get("flip_vertical", True)),
    )
