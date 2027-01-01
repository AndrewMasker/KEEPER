"""Lazy-imported MuJoCo replay helper for LIBERO demonstrations.

Isolated from ``keeper/data/inspect.py`` and ``keeper/data/sources/libero/source.py``
so offline CPU tests, HDF5 inspection, and token caching never import ``libero``,
``robosuite``, or ``mujoco`` unless replay is explicitly requested.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path

import numpy as np

from keeper.data.base import EpisodeData
from .config import DEFAULT_CAMERAS
from .source import orient_libero_frame


@dataclass(frozen=True)
class ReplayResult:
    """Summary and rendered upright frames from replaying a LIBERO episode in MuJoCo."""

    steps: int                                                    # number of replayed steps (<= episode length if stopped early)
    success: bool                                                 # whether MuJoCo's task goal predicate succeeded
    max_ee_pos_err: float | None                                  # max L2 ee_pos drift vs. recorded demo (meters)
    rgb: np.ndarray | None                                        # (T_replayed, n_cam, H, W, 3) uint8 upright frames
    aborted: bool = False                                         # True if ``on_step`` returned False (e.g. viewer window closed)


def _ensure_libero_config() -> None:
    """Write LIBERO's default ``config.yaml`` if missing so importing ``libero`` never prompts interactively."""
    config_dir = Path(os.environ.get("LIBERO_CONFIG_PATH", "~/.libero")).expanduser()
    config_file = config_dir / "config.yaml"
    if config_file.is_file():
        return
    try:
        spec = importlib.util.find_spec("libero")                 # inspect package location without importing libero
    except ValueError:                                            # injected stub in sys.modules with __spec__=None
        return
    if spec is None or not spec.submodule_search_locations:
        return                                                    # let the subsequent import raise ModuleNotFoundError
    root = Path(next(iter(spec.submodule_search_locations))).resolve() / "libero"
    config_dir.mkdir(parents=True, exist_ok=True)
    # Match libero.libero.get_default_path_dict(); KEEPER reads datasets via --root / KEEPER_DATA_ROOT, not this file.
    lines = [
        f"benchmark_root: {root}",
        f"bddl_files: {root / 'bddl_files'}",
        f"init_states: {root / 'init_files'}",
        f"datasets: {root.parent / 'datasets'}",
        f"assets: {root / 'assets'}",
    ]
    config_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def replay_episode(
    episode: EpisodeData,
    *,
    cameras: Sequence[str] = DEFAULT_CAMERAS,
    flip_vertical: bool = True,
    render_size: int = 128,
    on_step: Callable[[int, np.ndarray], bool] | None = None,
) -> ReplayResult:
    """Replay ``episode`` offscreen in MuJoCo from its saved initial state and actions.

    Always uses ``OffScreenRenderEnv`` so every requested camera (e.g. both
    ``agentview`` and ``eye_in_hand``) is rendered into upright ``(n_cam, H, W, 3)``
    RGB frames at each step. When ``on_step`` is supplied, calls
    ``on_step(step_idx, frame_rgb)`` after each captured frame and stops early
    if ``on_step`` returns ``False`` (for example when the user closes the
    live playback window).

    Lazy-imports ``libero`` and ``robosuite`` only when called, so inspecting
    HDF5 files without ``--mujoco`` never initializes MuJoCo or OpenGL.
    """
    states = episode.extra.get("states")
    if states is None or states.shape[0] == 0:
        raise ValueError(f"episode {episode.meta.episode_id!r} has no saved MuJoCo 'states' array to initialize replay")
    try:
        _ensure_libero_config()
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv
    except ModuleNotFoundError as e:
        raise RuntimeError(
            "MuJoCo replay requires `hf-libero`, `robosuite`, and `mujoco`; run `uv sync` to install them"
        ) from e

    suite = episode.meta.subset
    task = episode.meta.task
    prompt = episode.meta.prompt

    bench_dict = benchmark.get_benchmark_dict()
    if suite not in bench_dict:
        raise KeyError(f"suite {suite!r} not found in LIBERO benchmark_dict; available: {sorted(bench_dict)}")
    suite_obj = bench_dict[suite]()

    # Match the task by BDDL filename stem or language instruction.
    task_obj = None
    for idx in range(suite_obj.get_num_tasks()):
        cand = suite_obj.get_task(idx)
        bddl_stem = Path(cand.bddl_file).stem
        if bddl_stem == task or cand.name == task or cand.language.strip() == prompt:
            task_obj = cand
            break
    if task_obj is None:
        raise KeyError(f"could not match task {task!r} ({prompt!r}) inside LIBERO suite {suite!r}")

    bddl_path = Path(get_libero_path("bddl_files")) / task_obj.problem_folder / task_obj.bddl_file
    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl_path),
        camera_heights=render_size,
        camera_widths=render_size,
    )

    try:
        env.reset()
        obs = env.set_init_state(states[0])
        frames: list[np.ndarray] = []
        ee_errs: list[float] = []
        rec_ee = episode.proprio_parts.get("ee_pos")
        success = False
        aborted = False
        steps_run = 0

        def _capture(cur_obs: dict) -> np.ndarray:
            cam_imgs = []
            for cam in cameras:
                key = "agentview_image" if cam == "agentview" else "robot0_eye_in_hand_image"
                cam_imgs.append(orient_libero_frame(np.asarray(cur_obs[key], dtype=np.uint8), flip_vertical=flip_vertical))
            return np.stack(cam_imgs, axis=0)                     # (n_cam, H, W, 3)

        frame0 = _capture(obs)
        frames.append(frame0)
        if on_step is not None and not on_step(0, frame0):
            aborted = True

        if not aborted:
            for step_idx, act in enumerate(episode.actions):
                obs, _reward, done, _info = env.step(act.tolist())
                steps_run = step_idx + 1
                if step_idx + 1 < episode.actions.shape[0]:
                    frame_t = _capture(obs)
                    frames.append(frame_t)
                    if on_step is not None and not on_step(step_idx + 1, frame_t):
                        aborted = True
                if rec_ee is not None and "robot0_eef_pos" in obs and step_idx + 1 < rec_ee.shape[0]:
                    ee_errs.append(float(np.linalg.norm(np.asarray(obs["robot0_eef_pos"]) - rec_ee[step_idx + 1])))
                if done or env.check_success():
                    success = True
                if aborted:
                    break
    finally:
        env.close()

    return ReplayResult(
        steps=steps_run if steps_run > 0 else int(episode.actions.shape[0]),
        success=success,
        max_ee_pos_err=(max(ee_errs) if ee_errs else None),
        rgb=np.stack(frames, axis=0),                             # (T_replayed, n_cam, H, W, 3) uint8 upright
        aborted=aborted,
    )
