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
    # Check for an existing LIBERO config.yaml before inspecting the installed package.
    config_dir = Path(os.environ.get("LIBERO_CONFIG_PATH", "~/.libero")).expanduser()  # honors LIBERO's own env override
    config_file = config_dir / "config.yaml"                      # file LIBERO reads on import (prompts via input() if absent)
    if config_file.is_file():                                     # nothing to do if user or earlier run already created it
        return

    # Locate the installed libero package without importing it (importing triggers an interactive prompt).
    try:
        spec = importlib.util.find_spec("libero")                 # inspect package location without executing libero/__init__.py
    except ValueError:                                            # injected test stub in sys.modules with __spec__=None
        return                                                    # stubbed libero does not need a real config.yaml on disk
    if spec is None or not spec.submodule_search_locations:       # package is not installed in this environment
        return                                                    # let the subsequent import raise ModuleNotFoundError
    root = Path(next(iter(spec.submodule_search_locations))).resolve() / "libero"  # inner libero/libero assets root
    config_dir.mkdir(parents=True, exist_ok=True)                 # create ~/.libero (or LIBERO_CONFIG_PATH) directory
    # Match libero.libero.get_default_path_dict(); KEEPER reads datasets via --root / KEEPER_DATA_ROOT, not this file.
    lines = [                                                     # minimal YAML entries expected by libero.libero.get_libero_path()
        f"benchmark_root: {root}",
        f"bddl_files: {root / 'bddl_files'}",
        f"init_states: {root / 'init_files'}",
        f"datasets: {root.parent / 'datasets'}",
        f"assets: {root / 'assets'}",
    ]
    config_file.write_text("\n".join(lines) + "\n", encoding="utf-8")  # write config before first libero import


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
    # Verify the episode carries saved MuJoCo simulator states and lazily import LIBERO.
    states = episode.extra.get("states")                          # (T, d_state) float64 MuJoCo physics states from HDF5
    if states is None or states.shape[0] == 0:                    # replay needs states[0] to match the recorded initial physics
        raise ValueError(f"episode {episode.meta.episode_id!r} has no saved MuJoCo 'states' array to initialize replay")
    try:
        _ensure_libero_config()                                   # pre-create config.yaml so libero import never blocks on stdin
        from libero.libero import benchmark, get_libero_path      # lazy import keeps MuJoCo/OpenGL out of offline CPU tests
        from libero.libero.envs import OffScreenRenderEnv         # offscreen multi-camera MuJoCo renderer
    except ModuleNotFoundError as e:                              # surface an actionable install hint if simulator deps are absent
        raise RuntimeError(
            "MuJoCo replay requires `hf-libero`, `robosuite`, and `mujoco`; run `uv sync` to install them"
        ) from e

    # Resolve the LIBERO benchmark suite and match this episode's task to its BDDL file.
    suite = episode.meta.subset                                   # LIBERO suite name (e.g. "libero_spatial")
    task = episode.meta.task                                      # canonical task stem (HDF5 filename without "_demo")
    prompt = episode.meta.prompt                                  # natural-language instruction used as fallback match key

    bench_dict = benchmark.get_benchmark_dict()                   # registry mapping suite name -> LIBERO Benchmark class
    if suite not in bench_dict:                                   # fail loudly on unknown or non-LIBERO suite names
        raise KeyError(f"suite {suite!r} not found in LIBERO benchmark_dict; available: {sorted(bench_dict)}")
    suite_obj = bench_dict[suite]()                               # instantiate suite to enumerate its registered BDDL tasks

    # Match the task by BDDL filename stem, canonical name, or language instruction.
    task_obj = None                                               # matched LIBERO Task descriptor
    for idx in range(suite_obj.get_num_tasks()):                  # scan all tasks registered in this suite
        cand = suite_obj.get_task(idx)                            # candidate Task with bddl_file, name, and language
        bddl_stem = Path(cand.bddl_file).stem                     # BDDL filename without ".bddl" matches HDF5 stem without "_demo"
        if bddl_stem == task or cand.name == task or cand.language.strip() == prompt:  # match by stem, name, or prompt text
            task_obj = cand                                       # store matched task definition
            break                                                 # stop searching once matched
    if task_obj is None:                                          # fail loudly if no BDDL matches the recorded episode
        raise KeyError(f"could not match task {task!r} ({prompt!r}) inside LIBERO suite {suite!r}")

    # Instantiate the offscreen MuJoCo environment from the matched BDDL scene definition.
    bddl_path = Path(get_libero_path("bddl_files")) / task_obj.problem_folder / task_obj.bddl_file  # absolute path to BDDL file
    env = OffScreenRenderEnv(                                     # headless robosuite/MuJoCo env rendering square RGB frames
        bddl_file_name=str(bddl_path),
        camera_heights=render_size,
        camera_widths=render_size,
    )

    # Reset physics to states[0], replay recorded actions open-loop, capture upright frames, and measure ee_pos drift.
    try:
        env.reset()                                               # initialize MuJoCo simulation and robosuite controllers
        obs = env.set_init_state(states[0])                       # teleport MuJoCo qpos/qvel to exact recorded t=0 state
        frames: list[np.ndarray] = []                             # collected (n_cam, H, W, 3) uint8 upright frames across replay
        ee_errs: list[float] = []                                 # per-step L2 end-effector position drift vs. recorded demo (meters)
        rec_ee = episode.proprio_parts.get("ee_pos")              # (T, 3) float32 recorded end-effector xyz in meters (optional)
        success = False                                           # latched True once MuJoCo's task goal predicate succeeds
        aborted = False                                           # set True if on_step callback requests early stop
        steps_run = 0                                             # count of executed simulator transitions

        def _capture(cur_obs: dict) -> np.ndarray:
            cam_imgs = []                                         # per-camera upright (H, W, 3) uint8 images
            for cam in cameras:                                   # preserve caller's camera ordering
                key = "agentview_image" if cam == "agentview" else "robot0_eye_in_hand_image"  # robosuite obs dict camera keys
                cam_imgs.append(orient_libero_frame(np.asarray(cur_obs[key], dtype=np.uint8), flip_vertical=flip_vertical))  # flip OpenGL -> upright
            return np.stack(cam_imgs, axis=0)                     # (n_cam, H, W, 3) uint8 upright

        frame0 = _capture(obs)                                    # render t=0 observation before applying the first action
        frames.append(frame0)                                     # store initial frame so frames aligns with recorded timesteps
        if on_step is not None and not on_step(0, frame0):        # deliver t=0 frame to optional live viewer callback
            aborted = True                                        # viewer closed before stepping started

        if not aborted:                                           # step through recorded 7-D OSC_POSE actions in open loop
            for step_idx, act in enumerate(episode.actions):      # act: (7,) raw OSC_POSE command in [-1, 1]
                obs, _reward, done, _info = env.step(act.tolist())  # robosuite expects a plain Python list/1D action vector
                steps_run = step_idx + 1                          # advance completed step counter
                if step_idx + 1 < episode.actions.shape[0]:       # capture obs_{t+1} while staying aligned to length T
                    frame_t = _capture(obs)                       # (n_cam, H, W, 3) uint8 upright frame after step
                    frames.append(frame_t)                        # append post-step multi-camera frame
                    if on_step is not None and not on_step(step_idx + 1, frame_t):  # allow viewer to abort mid-replay
                        aborted = True                            # flag abort after recording drift/success for this step
                if rec_ee is not None and "robot0_eef_pos" in obs and step_idx + 1 < rec_ee.shape[0]:  # check physics fidelity
                    ee_errs.append(float(np.linalg.norm(np.asarray(obs["robot0_eef_pos"]) - rec_ee[step_idx + 1])))  # L2 drift in meters
                if done or env.check_success():                   # latch success once MuJoCo's goal predicate triggers
                    success = True                                # mark episode as solved during replay
                if aborted:                                       # stop stepping immediately when viewer closed
                    break
    finally:
        env.close()                                               # always release MuJoCo/OpenGL context even on exception

    # Return replay diagnostics and stacked upright RGB frames.
    return ReplayResult(
        steps=steps_run if steps_run > 0 else int(episode.actions.shape[0]),  # fallback to action count if aborted at step 0
        success=success,                                          # True if task goal predicate succeeded at any step
        max_ee_pos_err=(max(ee_errs) if ee_errs else None),       # worst-case L2 ee_pos drift in meters (None if unmeasured)
        rgb=np.stack(frames, axis=0),                             # (T_replayed, n_cam, H, W, 3) uint8 upright
        aborted=aborted,                                          # True when on_step stopped replay early
    )
