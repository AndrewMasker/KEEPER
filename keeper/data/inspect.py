"""Dataset-agnostic episode inspector with optional plugin simulator replay.

Works immediately on any dataset plugin under ``keeper/data/sources/<name>/``
without requiring a token cache or initializing any simulator/OpenGL backend.
Passing ``--replay`` (or ``--mujoco`` / ``--viewer``) lazily loads the source's
optional ``keeper/data/sources/<dataset>/replay.py`` module.

Examples::

    # Inspect episode 0 of task 0 in libero_spatial, saving an upright preview grid + GIF:
    uv run python -m keeper.data.inspect --root /mnt/ssd/libero --suite libero_spatial \\
        --task-index 0 --episode 0 --save-grid preview.png --save-gif preview.gif

    # Inspect a single HDF5 file directly:
    uv run python -m keeper.data.inspect --file /mnt/ssd/libero/libero_spatial/..._demo.hdf5 \\
        --demo 0 --save-grid preview.png

    # Replay live in MuJoCo (lazy-imports libero/robosuite only when requested):
    uv run python -m keeper.data.inspect --file /mnt/ssd/libero/libero_spatial/..._demo.hdf5 \\
        --demo 0 --mujoco --viewer
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import importlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from keeper.data.base import EpisodeData, detect_noop_steps
from keeper.registry import get_data_source_hook


def format_episode_summary(
    episode: EpisodeData,
    *,
    total_episodes: int,
    control_hz: float,
    noop_eps: float,
) -> str:
    """Build a readable multi-line inspection summary for one ``EpisodeData`` record."""
    meta = episode.meta
    t = episode.actions.shape[0]
    noops = detect_noop_steps(episode.actions, eps=noop_eps)
    n_noops = int(noops.sum())
    pct = 100.0 * n_noops / max(t, 1)
    lines = [
        f"[inspect] source : {meta.source}",
        f"[inspect] subset : {meta.subset}",
        f"[inspect] task   : {meta.task}",
        f"[inspect] prompt : {meta.prompt!r}",
        f"[inspect] episode: {meta.episode_id} (of {total_episodes} episodes in task)",
        f"[inspect] length : {t} steps ({t / max(control_hz, 1e-6):.2f}s at {control_hz:g} Hz) | no-ops: {n_noops} ({pct:.1f}%)",
        f"[inspect] actions: shape={tuple(episode.actions.shape)}, "
        f"min={episode.actions.min():.3f}, max={episode.actions.max():.3f}, "
        f"last_dim=[{episode.actions[:, -1].min():.1f}, {episode.actions[:, -1].max():.1f}]",
    ]
    if episode.rgb is not None:
        lines.append(f"[inspect] rgb    : shape={tuple(episode.rgb.shape)} (T, n_cam, H, W, 3) uint8 upright")
    for extra_k, extra_v in sorted(episode.extra.items()):
        shape_str = str(tuple(extra_v.shape)) if hasattr(extra_v, "shape") else type(extra_v).__name__
        lines.append(f"[inspect] extra[{extra_k}]: {shape_str}")
    for key, arr in episode.proprio_parts.items():
        lines.append(
            f"[inspect] proprio[{key:14s}]: shape={tuple(arr.shape)}, "
            f"min={arr.min():+.3f}, mean={arr.mean():+.3f}, max={arr.max():+.3f}"
        )
    return "\n".join(lines)


def save_contact_sheet(
    rgb: np.ndarray,
    out_path: str | Path,
    *,
    cameras: Sequence[str],
    n_cols: int = 8,
    compare_rgb: np.ndarray | None = None,
    source_label: str = "rec",
) -> Path:
    """Save an upright contact-sheet PNG with one row per camera (plus optional simulator replay rows).

    Args:
        rgb: ``(T, n_cam, H, W, 3)`` uint8 upright frames from the recorded episode.
        out_path: destination PNG path.
        cameras: camera labels matching axis 1 of ``rgb``.
        n_cols: number of evenly spaced frames across the episode.
        compare_rgb: optional ``(T_sim, n_cam, H, W, 3)`` simulator replay frames
            drawn directly beneath the recorded rows for visual comparison.
        source_label: row prefix for recorded camera rows (default ``"rec"``).
    """
    t, _n_cam, h, w, _ = rgb.shape
    cols = min(max(int(n_cols), 1), t)
    indices = np.linspace(0, t - 1, cols, dtype=int)

    rows: list[tuple[str, np.ndarray]] = []
    for c_idx, cam in enumerate(cameras):
        rows.append((f"{source_label}:{cam}", rgb[indices, c_idx]))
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
    fps: float = 20.0,
    stride: int = 1,
    compare_rgb: np.ndarray | None = None,
) -> Path:
    """Save an upright animated GIF stacking cameras horizontally (and optional simulator replay below)."""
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
    duration_ms = max(int(round(1000.0 * step / max(fps, 1e-6))), 10)
    pil_frames[0].save(dest, save_all=True, append_images=pil_frames[1:], duration=duration_ms, loop=0)
    return dest


def _load_replay_hook(dataset: str):
    """Lazily import ``keeper.data.sources.<dataset>.replay.replay_episode``."""
    module_name = f"keeper.data.sources.{dataset}.replay"
    try:
        mod = importlib.import_module(module_name)
    except ModuleNotFoundError as e:
        if e.name not in (module_name, f"keeper.data.sources.{dataset}", "keeper.data.sources"):
            raise
        raise KeyError(f"dataset {dataset!r} has no simulator replay module ({module_name})") from None
    if not hasattr(mod, "replay_episode"):
        raise KeyError(f"{module_name} has no replay_episode()")
    return mod.replay_episode


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for ``python -m keeper.data.inspect``."""
    parser = argparse.ArgumentParser(description="Inspect a recorded demonstration and optionally replay it in a simulator.")
    parser.add_argument("--dataset", default="libero", help="Dataset source plugin under keeper/data/sources/ (default: libero).")
    parser.add_argument("--file", default=None, help="Optional direct episode file path (for plugins supporting --file).")
    parser.add_argument("--root", default=None, help="Dataset root directory (defaults to $KEEPER_DATA_ROOT or source default).")
    parser.add_argument("--subset", "--suite", dest="subset", default="libero_spatial",
                        help="Subset/suite to inspect when --file is omitted.")
    parser.add_argument("--task-index", type=int, default=0, help="0-based task index inside --subset when --file is omitted.")
    parser.add_argument("--episode", "--demo", dest="episode", default="0",
                        help="Episode index or ID (e.g. '0' or 'demo_0').")
    parser.add_argument("--noop-eps", type=float, default=1e-4, help="Threshold for no-op step reporting.")
    parser.add_argument("--no-flip", action="store_true", help="Disable source vertical flip (inspect raw frame orientation).")
    parser.add_argument("--save-grid", default=None, help="Optional path to save an upright contact-sheet PNG.")
    parser.add_argument("--save-gif", default=None, help="Optional path to save an upright animated GIF.")
    parser.add_argument("--gif-stride", type=int, default=2, help="Frame stride for --save-gif.")
    parser.add_argument("--replay", "--mujoco", dest="replay", action="store_true",
                        help="Replay the episode in the source's simulator (if supported).")
    parser.add_argument("--viewer", action="store_true", help="Open an interactive onscreen simulator window (implies --replay).")
    args = parser.parse_args(argv)

    flip = not args.no_flip
    if args.file is not None:
        read_file = get_data_source_hook(args.dataset, "read_file_episode")
        episode, total_episodes, control_hz, cameras = read_file(args.file, args.episode, flip_vertical=flip)
    else:
        build_cli = get_data_source_hook(args.dataset, "build_cli_source")
        source = build_cli(root=args.root, subsets=[args.subset], flip_vertical=flip)
        try:
            all_eps = source.discover_episodes()
            # Group discovered episodes by task in deterministic order.
            tasks: list[tuple[str, list]] = []
            seen: dict[str, int] = {}
            for ep in all_eps:
                if ep.task not in seen:
                    seen[ep.task] = len(tasks)
                    tasks.append((ep.task, []))
                tasks[seen[ep.task]][1].append(ep)
            if not 0 <= args.task_index < len(tasks):
                raise SystemExit(f"--task-index {args.task_index} out of range [0, {len(tasks) - 1}] for {args.subset}")
            task_eps = tasks[args.task_index][1]
            # Match either numeric 0-based index or exact episode_id string.
            chosen = None
            if str(args.episode).isdigit():
                ep_idx = int(args.episode)
                if 0 <= ep_idx < len(task_eps):
                    chosen = task_eps[ep_idx]
            if chosen is None:
                for cand in task_eps:
                    if cand.episode_id == str(args.episode):
                        chosen = cand
                        break
            if chosen is None:
                raise SystemExit(f"episode {args.episode!r} not found in task {tasks[args.task_index][0]!r}")
            episode = source.read_episode(chosen, load_rgb=True)
            total_episodes = len(task_eps)
            control_hz = source.control_hz
            cameras = tuple(source.cfg.cameras)
        finally:
            source.close()

    print(format_episode_summary(episode, total_episodes=total_episodes, control_hz=control_hz, noop_eps=args.noop_eps))

    sim_rgb: np.ndarray | None = None
    if args.replay or args.viewer:
        replay_fn = _load_replay_hook(args.dataset)
        replay = replay_fn(episode, cameras=cameras, flip_vertical=flip, viewer=args.viewer)
        err_str = f"{replay.max_ee_pos_err:.4f} m" if replay.max_ee_pos_err is not None else "n/a"
        print(f"[inspect] replay : steps={replay.steps}, success={replay.success}, max_ee_pos_err={err_str}")
        sim_rgb = replay.rgb

    if args.save_grid and episode.rgb is not None:
        out = save_contact_sheet(episode.rgb, args.save_grid, cameras=cameras, compare_rgb=sim_rgb)
        print(f"[inspect] saved contact sheet -> {out}")
    if args.save_gif and episode.rgb is not None:
        out = save_side_by_side_gif(episode.rgb, args.save_gif, fps=control_hz, stride=args.gif_stride, compare_rgb=sim_rgb)
        print(f"[inspect] saved animation -> {out}")


if __name__ == "__main__":  # run as `uv run python -m keeper.data.inspect --file ...`
    main()
