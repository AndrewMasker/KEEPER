"""Inspect individual LIBERO HDF5 demonstrations and optionally replay them in MuJoCo.

Completely independent of offline token caching: works immediately on any
downloaded LIBERO ``.hdf5`` file without initializing MuJoCo or OpenGL.
Passing ``--mujoco`` lazily imports ``libero`` and ``robosuite`` to replay
the saved initial state and action sequence live in MuJoCo (either onscreen
with ``--viewer`` or headless into side-by-side comparison grids/GIFs).

Examples::

    # Inspect metadata, action/proprio ranges, no-ops, and save upright preview grid + GIF:
    uv run python -m keeper.data.inspect --file /mnt/ssd/libero/libero_spatial/pick_up_..._demo.hdf5 \\
        --demo 0 --save-grid preview.png --save-gif preview.gif

    # Replay the exact same demo live in MuJoCo:
    uv run python -m keeper.data.inspect --file /mnt/ssd/libero/libero_spatial/pick_up_..._demo.hdf5 \\
        --demo 0 --mujoco --viewer
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw

from keeper.data.config import (
    DEFAULT_CAMERAS,
    DEFAULT_PROPRIO_KEYS,
    ENV_DATA_ROOT,
    LIBERO_SUITES,
    resolve_data_path,
)
from keeper.data.libero import (
    DemoData,
    detect_noop_steps,
    discover_task_files,
    list_demo_keys,
    orient_libero_frame,
    read_demo,
)

LIBERO_HZ = 20.0                                                  # LIBERO control rate (20 Hz)


@dataclass(frozen=True)
class ReplayResult:
    """Summary and optional rendered frames from replaying a demo in MuJoCo."""

    steps: int                                                    # number of replayed action steps
    success: bool                                                 # whether MuJoCo's task goal predicate succeeded
    max_ee_pos_err: float | None                                  # max L2 ee_pos drift vs. recorded demo (meters)
    rgb: np.ndarray | None                                        # (T, n_cam, H, W, 3) uint8 upright frames (headless)


def _format_demo_summary(demo: DemoData, total_demos: int, noop_eps: float) -> str:
    """Build a readable multi-line inspection summary for one LIBERO demo."""
    t = demo.actions.shape[0]
    noops = detect_noop_steps(demo.actions, eps=noop_eps)
    n_noops = int(noops.sum())
    pct = 100.0 * n_noops / max(t, 1)
    lines = [
        f"[inspect] suite  : {demo.suite}",
        f"[inspect] task   : {demo.task}",
        f"[inspect] prompt : {demo.prompt!r}",
        f"[inspect] demo   : {demo.demo} (of {total_demos} demos in file)",
        f"[inspect] length : {t} steps ({t / LIBERO_HZ:.2f}s at {int(LIBERO_HZ)} Hz) | no-ops: {n_noops} ({pct:.1f}%)",
        f"[inspect] actions: shape={tuple(demo.actions.shape)}, "
        f"min={demo.actions.min():.3f}, max={demo.actions.max():.3f}, "
        f"gripper=[{demo.actions[:, -1].min():.1f}, {demo.actions[:, -1].max():.1f}]",
    ]
    if demo.rgb is not None:
        lines.append(f"[inspect] rgb    : shape={tuple(demo.rgb.shape)} (T, n_cam, H, W, 3) uint8 upright")
    if demo.states is not None:
        lines.append(f"[inspect] states : shape={tuple(demo.states.shape)} (MuJoCo full state present)")
    for key, arr in demo.proprio_parts.items():
        lines.append(
            f"[inspect] proprio[{key:14s}]: shape={tuple(arr.shape)}, "
            f"min={arr.min():+.3f}, mean={arr.mean():+.3f}, max={arr.max():+.3f}"
        )
    return "\n".join(lines)


def save_contact_sheet(
    rgb: np.ndarray,
    out_path: str | Path,
    *,
    cameras: Sequence[str] = DEFAULT_CAMERAS,
    n_cols: int = 8,
    compare_rgb: np.ndarray | None = None,
) -> Path:
    """Save an upright contact-sheet PNG with one row per camera (plus optional MuJoCo replay rows).

    Args:
        rgb: ``(T, n_cam, H, W, 3)`` uint8 upright frames from the HDF5 demo.
        out_path: destination PNG path.
        cameras: camera labels matching axis 1 of ``rgb``.
        n_cols: number of evenly spaced frames across the episode.
        compare_rgb: optional ``(T_sim, n_cam, H, W, 3)`` MuJoCo replay frames
            drawn directly beneath the recorded rows for visual comparison.
    """
    t, n_cam, h, w, _ = rgb.shape
    cols = min(max(int(n_cols), 1), t)
    indices = np.linspace(0, t - 1, cols, dtype=int)

    rows: list[tuple[str, np.ndarray]] = []
    for c_idx, cam in enumerate(cameras):
        rows.append((f"hdf5:{cam}", rgb[indices, c_idx]))
        if compare_rgb is not None:
            sim_idx = np.clip(indices, 0, compare_rgb.shape[0] - 1)
            rows.append((f"sim:{cam}", compare_rgb[sim_idx, c_idx]))

    pad = 4
    header_h = 18
    canvas_w = cols * (w + pad) + pad
    canvas_h = len(rows) * (h + header_h + pad) + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(24, 24, 24))
    draw = ImageDraw.Draw(canvas)

    for r_idx, (label, frames) in enumerate(rows):
        y0 = pad + r_idx * (h + header_h + pad)
        for c_idx, frame in enumerate(frames):
            x0 = pad + c_idx * (w + pad)
            title = f"{label} t={int(indices[c_idx])}" if c_idx == 0 else f"t={int(indices[c_idx])}"
            draw.text((x0 + 2, y0 + 2), title, fill=(230, 230, 230))
            canvas.paste(Image.fromarray(frame), (x0, y0 + header_h))

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest)
    return dest


def save_side_by_side_gif(
    rgb: np.ndarray,
    out_path: str | Path,
    *,
    fps: float = LIBERO_HZ,
    stride: int = 1,
    compare_rgb: np.ndarray | None = None,
) -> Path:
    """Save an upright animated GIF stacking cameras horizontally (and optional MuJoCo replay below)."""
    t = rgb.shape[0]
    step = max(int(stride), 1)
    pil_frames: list[Image.Image] = []
    for i in range(0, t, step):
        top = np.concatenate([rgb[i, c] for c in range(rgb.shape[1])], axis=1)
        if compare_rgb is not None:
            j = min(i, compare_rgb.shape[0] - 1)
            bot = np.concatenate([compare_rgb[j, c] for c in range(compare_rgb.shape[1])], axis=1)
            frame = np.concatenate([top, bot], axis=0)
        else:
            frame = top
        pil_frames.append(Image.fromarray(frame))

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(int(round(1000.0 * step / fps)), 10)
    pil_frames[0].save(dest, save_all=True, append_images=pil_frames[1:], duration=duration_ms, loop=0)
    return dest


def _ensure_libero_config() -> None:
    """Write LIBERO's default ``config.yaml`` if missing so importing ``libero`` never prompts interactively."""
    config_dir = Path(os.environ.get("LIBERO_CONFIG_PATH", "~/.libero")).expanduser()
    config_file = config_dir / "config.yaml"
    if config_file.is_file():
        return
    spec = importlib.util.find_spec("libero")                     # inspect package location without importing libero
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


def replay_demo_in_mujoco(
    demo: DemoData,
    *,
    cameras: Sequence[str] = DEFAULT_CAMERAS,
    flip_vertical: bool = True,
    viewer: bool = False,
    render_size: int = 128,
) -> ReplayResult:
    """Replay ``demo`` from its saved initial MuJoCo state and actions.

    Lazy-imports ``libero`` and ``robosuite`` only when called, so inspecting
    HDF5 files without ``--mujoco`` never initializes MuJoCo or OpenGL.
    """
    if demo.states is None or demo.states.shape[0] == 0:
        raise ValueError(f"demo {demo.demo!r} has no saved MuJoCo 'states' array to initialize replay")
    try:
        _ensure_libero_config()
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv
        from libero.libero.envs.env_wrapper import ControlEnv
    except ModuleNotFoundError as e:
        raise RuntimeError(
            "MuJoCo replay requires `hf-libero`, `robosuite`, and `mujoco`; run `uv sync` to install them"
        ) from e

    bench_dict = benchmark.get_benchmark_dict()
    if demo.suite not in bench_dict:
        raise KeyError(f"suite {demo.suite!r} not found in LIBERO benchmark_dict; available: {sorted(bench_dict)}")
    suite_obj = bench_dict[demo.suite]()

    # Match the task by BDDL filename stem or language instruction.
    task_obj = None
    for idx in range(suite_obj.get_num_tasks()):
        cand = suite_obj.get_task(idx)
        bddl_stem = Path(cand.bddl_file).stem
        if bddl_stem == demo.task or cand.name == demo.task or cand.language.strip() == demo.prompt:
            task_obj = cand
            break
    if task_obj is None:
        raise KeyError(f"could not match task {demo.task!r} ({demo.prompt!r}) inside LIBERO suite {demo.suite!r}")

    bddl_path = Path(get_libero_path("bddl_files")) / task_obj.problem_folder / task_obj.bddl_file
    env_cls = ControlEnv if viewer else OffScreenRenderEnv
    env_kwargs = dict(
        bddl_file_name=str(bddl_path),
        camera_heights=render_size,
        camera_widths=render_size,
    )
    if viewer:
        env_kwargs["has_renderer"] = True
        env_kwargs["has_offscreen_renderer"] = True
        env_kwargs["render_camera"] = "agentview"
    env = env_cls(**env_kwargs)

    try:
        env.reset()
        obs = env.set_init_state(demo.states[0])
        frames: list[np.ndarray] = []
        ee_errs: list[float] = []
        rec_ee = demo.proprio_parts.get("ee_pos")
        success = False

        def _capture(cur_obs: dict) -> np.ndarray:
            cam_imgs = []
            for cam in cameras:
                key = "agentview_image" if cam == "agentview" else "robot0_eye_in_hand_image"
                cam_imgs.append(orient_libero_frame(np.asarray(cur_obs[key], dtype=np.uint8), flip_vertical=flip_vertical))
            return np.stack(cam_imgs, axis=0)                     # (n_cam, H, W, 3)

        frames.append(_capture(obs))
        if viewer:
            env.env.render()

        for step_idx, act in enumerate(demo.actions):
            obs, _reward, done, _info = env.step(act.tolist())
            if viewer:
                env.env.render()
            if step_idx + 1 < demo.actions.shape[0]:
                frames.append(_capture(obs))
            if rec_ee is not None and "robot0_eef_pos" in obs and step_idx + 1 < rec_ee.shape[0]:
                ee_errs.append(float(np.linalg.norm(np.asarray(obs["robot0_eef_pos"]) - rec_ee[step_idx + 1])))
            if done or env.check_success():
                success = True
    finally:
        env.close()

    return ReplayResult(
        steps=int(demo.actions.shape[0]),
        success=success,
        max_ee_pos_err=(max(ee_errs) if ee_errs else None),
        rgb=np.stack(frames, axis=0),                             # (T, n_cam, H, W, 3) uint8 upright
    )


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for ``python -m keeper.data.inspect``."""
    parser = argparse.ArgumentParser(description="Inspect a LIBERO HDF5 demonstration and optionally replay it in MuJoCo.")
    parser.add_argument("--file", default=None, help="Path to a LIBERO *_demo.hdf5 file.")
    parser.add_argument("--root", default=None, help=f"LIBERO data root (defaults to ${ENV_DATA_ROOT} or data/libero) when --file is omitted.")
    parser.add_argument("--suite", default="libero_spatial", choices=LIBERO_SUITES, help="Suite to inspect when --file is omitted.")
    parser.add_argument("--task-index", type=int, default=0, help="0-based task index inside --suite when --file is omitted.")
    parser.add_argument("--demo", default="0", help="Demo index or key (e.g. '0' or 'demo_0').")
    parser.add_argument("--noop-eps", type=float, default=1e-4, help="Threshold for no-op step reporting.")
    parser.add_argument("--no-flip", action="store_true", help="Disable vertical flip (inspect raw OpenGL orientation).")
    parser.add_argument("--save-grid", default=None, help="Optional path to save an upright contact-sheet PNG.")
    parser.add_argument("--save-gif", default=None, help="Optional path to save an upright animated GIF.")
    parser.add_argument("--gif-stride", type=int, default=2, help="Frame stride for --save-gif (default 2 = 10 fps preview).")
    parser.add_argument("--mujoco", action="store_true", help="Replay the demo in MuJoCo from its saved initial state and actions.")
    parser.add_argument("--viewer", action="store_true", help="Open an interactive onscreen MuJoCo window (implies --mujoco).")
    args = parser.parse_args(argv)

    if args.file is not None:
        hdf5_path = Path(args.file).expanduser()
        suite = hdf5_path.parent.name
    else:
        root = resolve_data_path(args.root, ENV_DATA_ROOT, "data/libero")
        tasks = discover_task_files(root, [args.suite])
        if not 0 <= args.task_index < len(tasks):
            raise SystemExit(f"--task-index {args.task_index} out of range [0, {len(tasks) - 1}] for {args.suite}")
        hdf5_path = tasks[args.task_index].path
        suite = args.suite

    demo_key = args.demo if str(args.demo).startswith("demo_") else f"demo_{args.demo}"
    with h5py.File(hdf5_path, "r") as f:
        total_demos = len(list_demo_keys(f))

    flip = not args.no_flip
    demo = read_demo(
        hdf5_path,
        demo_key,
        suite=suite,
        cameras=DEFAULT_CAMERAS,
        proprio_keys=DEFAULT_PROPRIO_KEYS,
        flip_vertical=flip,
        load_rgb=True,
    )
    print(_format_demo_summary(demo, total_demos=total_demos, noop_eps=args.noop_eps))

    sim_rgb: np.ndarray | None = None
    if args.mujoco or args.viewer:
        replay = replay_demo_in_mujoco(demo, cameras=DEFAULT_CAMERAS, flip_vertical=flip, viewer=args.viewer)
        err_str = f"{replay.max_ee_pos_err:.4f} m" if replay.max_ee_pos_err is not None else "n/a"
        print(f"[inspect] mujoco : steps={replay.steps}, success={replay.success}, max_ee_pos_err={err_str}")
        sim_rgb = replay.rgb

    if args.save_grid and demo.rgb is not None:
        out = save_contact_sheet(demo.rgb, args.save_grid, cameras=DEFAULT_CAMERAS, compare_rgb=sim_rgb)
        print(f"[inspect] saved contact sheet -> {out}")
    if args.save_gif and demo.rgb is not None:
        out = save_side_by_side_gif(demo.rgb, args.save_gif, stride=args.gif_stride, compare_rgb=sim_rgb)
        print(f"[inspect] saved animation -> {out}")


if __name__ == "__main__":  # run as `uv run python -m keeper.data.inspect --file ...`
    main()
