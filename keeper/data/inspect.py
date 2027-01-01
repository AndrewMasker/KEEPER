"""Dataset-agnostic episode inspector with multi-camera looping playback and optional simulator replay.

Works immediately on any dataset plugin under ``keeper/data/sources/<name>/``
without requiring a token cache or initializing any simulator/OpenGL backend.

- Passing ``--viewer`` opens an interactive multi-camera OpenCV playback window
  that loops continuously at the source's ``control_hz`` until closed (or
  ``q`` / ``Esc`` is pressed; ``Space`` toggles pause).
- Passing ``--replay`` / ``--mujoco`` lazily loads the source's optional
  ``keeper/data/sources/<dataset>/replay.py`` module. Combined with
  ``--viewer``, frames stream live during the first simulator pass (recorded
  cameras on top, simulator cameras on the bottom) and then loop smoothly.

Examples::

    # Inspect episode 0 of task 0 in libero_spatial, saving an upright preview grid + GIF:
    uv run python -m keeper.data.inspect --root /mnt/ssd/libero --suite libero_spatial \\
        --task-index 0 --episode 0 --save-grid preview.png --save-gif preview.gif

    # Watch all recorded cameras loop directly (no simulator needed):
    uv run python -m keeper.data.inspect --suite libero_spatial --task-index 0 --episode 1 --viewer

    # Replay in MuJoCo and loop both cameras (recorded vs. sim) until the window is closed:
    uv run python -m keeper.data.inspect --suite libero_spatial --task-index 0 --demo 1 --mujoco --viewer
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import importlib
from pathlib import Path
import time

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
    # Compute episode length and teleoperation no-op fraction before formatting the header lines.
    meta = episode.meta                                           # portable episode identity and prompt
    t = episode.actions.shape[0]                                  # raw episode length T in env steps
    noops = detect_noop_steps(episode.actions, eps=noop_eps)      # (T,) bool mask of stationary no-op steps
    n_noops = int(noops.sum())                                    # total no-op step count
    pct = 100.0 * n_noops / max(t, 1)                             # no-op percentage (guarded for 0-step episodes)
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
    # Append optional RGB dimensions, source-specific extra arrays, and per-field proprio ranges.
    if episode.rgb is not None:                                   # include visual shape when RGB frames were loaded
        lines.append(f"[inspect] rgb    : shape={tuple(episode.rgb.shape)} (T, n_cam, H, W, 3) uint8 upright")
    for extra_k, extra_v in sorted(episode.extra.items()):        # deterministic alphabetical order for extra source fields
        shape_str = str(tuple(extra_v.shape)) if hasattr(extra_v, "shape") else type(extra_v).__name__  # shape for arrays, type name otherwise
        lines.append(f"[inspect] extra[{extra_k}]: {shape_str}")
    for key, arr in episode.proprio_parts.items():                # raw physical unit ranges per proprioception field
        lines.append(
            f"[inspect] proprio[{key:14s}]: shape={tuple(arr.shape)}, "
            f"min={arr.min():+.3f}, mean={arr.mean():+.3f}, max={arr.max():+.3f}"
        )
    return "\n".join(lines)                                       # single printable multi-line report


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
    # Select evenly spaced timestamps across [0, T - 1] and interleave optional simulator rows under each camera.
    t, _n_cam, h, w, _ = rgb.shape                                # unpack episode length and single-camera resolution
    cols = min(max(int(n_cols), 1), t)                            # clamp column count to [1, T]
    indices = np.linspace(0, t - 1, cols, dtype=int)              # (cols,) evenly spaced frame indices from start to end

    rows: list[tuple[str, np.ndarray]] = []                       # (row_label, (cols, H, W, 3)) rows to render top-to-bottom
    for c_idx, cam in enumerate(cameras):
        rows.append((f"{source_label}:{cam}", rgb[indices, c_idx]))  # recorded camera row
        if compare_rgb is not None:                               # pair simulator replay directly below the matching recorded camera
            sim_idx = np.clip(indices, 0, compare_rgb.shape[0] - 1)  # clamp in case sim replay terminated earlier than demo
            rows.append((f"sim:{cam}", compare_rgb[sim_idx, c_idx]))

    # Allocate a dark grey canvas with per-cell header strips and paste each timestamped frame.
    pad = 4                                                       # pixel gutter between cells and canvas borders
    header_h = 18                                                 # pixel strip above each cell for label and timestamp text
    canvas_w = cols * (w + pad) + pad                             # total contact-sheet width in pixels
    canvas_h = len(rows) * (h + header_h + pad) + pad             # total contact-sheet height in pixels
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(24, 24, 24))  # dark grey background canvas
    draw = ImageDraw.Draw(canvas)                                 # 2D text drawer over canvas

    for r_idx, (label, frames) in enumerate(rows):
        y0 = pad + r_idx * (h + header_h + pad)                   # top pixel of this row's header strip
        for c_idx, frame in enumerate(frames):
            x0 = pad + c_idx * (w + pad)                          # left pixel of this column's cell
            title = f"{label} t={int(indices[c_idx])}" if c_idx == 0 else f"t={int(indices[c_idx])}"  # show row label on col 0 only
            draw.text((x0 + 2, y0 + 2), title, fill=(230, 230, 230))  # light grey cell header text
            canvas.paste(Image.fromarray(frame), (x0, y0 + header_h))  # paste upright RGB frame below header strip

    dest = Path(out_path)                                         # accept str or Path
    dest.parent.mkdir(parents=True, exist_ok=True)                # create output directory if needed
    canvas.save(dest)                                             # write PNG to disk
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
    # Stack all camera views horizontally per strided step, and optionally stack simulator replay underneath.
    t = rgb.shape[0]                                              # total recorded frames T
    step = max(int(stride), 1)                                    # frame subsampling stride (>= 1)
    pil_frames: list[Image.Image] = []                            # sequence of PIL frames for GIF encoding
    for i in range(0, t, step):
        top = np.concatenate([rgb[i, c] for c in range(rgb.shape[1])], axis=1)  # (H, n_cam * W, 3) uint8 recorded cameras side by side
        if compare_rgb is not None:                               # append matching simulator replay row beneath recorded row
            j = min(i, compare_rgb.shape[0] - 1)                  # clamp if simulator rollout is shorter than demo
            bot = np.concatenate([compare_rgb[j, c] for c in range(compare_rgb.shape[1])], axis=1)  # (H, n_cam * W, 3) uint8 sim cameras
            frame = np.concatenate([top, bot], axis=0)            # (2 * H, n_cam * W, 3) uint8 recorded on top, sim below
        else:
            frame = top                                           # single row when no simulator comparison is provided
        pil_frames.append(Image.fromarray(frame))                 # wrap uint8 RGB ndarray as PIL Image

    # Write an infinitely looping GIF with frame duration scaled by stride to preserve real-time playback speed.
    dest = Path(out_path)                                         # accept str or Path
    dest.parent.mkdir(parents=True, exist_ok=True)                # create output directory if needed
    duration_ms = max(int(round(1000.0 * step / max(fps, 1e-6))), 10)  # ms per GIF frame (>= 10ms GIF viewer floor)
    pil_frames[0].save(dest, save_all=True, append_images=pil_frames[1:], duration=duration_ms, loop=0)  # loop=0 -> infinite loop
    return dest


# ---------------------------------------------- multi-camera looping viewer


def _resize_panel(img: np.ndarray, target_h: int) -> np.ndarray:
    """Resize one ``(H, W, 3)`` uint8 RGB panel to height ``target_h`` preserving aspect ratio."""
    h, w, _ = img.shape                                           # source panel height and width
    if h == target_h:                                             # already target height: skip resampling
        return np.ascontiguousarray(img)                          # ensure contiguous uint8 memory layout
    target_w = max(int(round(w * (target_h / h))), 1)             # aspect-preserving target width (>= 1 px)
    return np.asarray(Image.fromarray(img).resize((target_w, target_h), Image.Resampling.BILINEAR), dtype=np.uint8)  # (target_h, target_w, 3) uint8


def compose_viewer_frame(
    rgb_step: np.ndarray,
    *,
    cameras: Sequence[str],
    step_idx: int,
    total_steps: int,
    control_hz: float,
    compare_step: np.ndarray | None = None,
    source_label: str = "rec",
    panel_size: int = 320,
    paused: bool = False,
    status: str = "",
) -> np.ndarray:
    """Compose one multi-camera viewer frame ``(H_out, W_out, 3)`` uint8 RGB with headers and HUD.

    Stacks all configured cameras horizontally (e.g. ``rec:agentview |
    rec:eye_in_hand``). When ``compare_step`` is supplied, adds a matching
    simulator row directly underneath (``sim:agentview | sim:eye_in_hand``).
    """
    if panel_size < 32:                                           # guard unreadably tiny viewer panels
        raise ValueError(f"panel_size must be >= 32; got {panel_size}")
    n_cam = rgb_step.shape[0]                                     # number of camera panels per row
    row_specs: list[tuple[str, np.ndarray]] = [(source_label, rgb_step)]  # top row: recorded cameras
    if compare_step is not None:                                  # optional second row: simulator cameras
        row_specs.append(("sim", compare_step))

    pad = 6                                                       # pixel gutter between panels and canvas edges
    hud_h = 24                                                    # top HUD bar height in pixels
    label_h = 20                                                  # per-row camera label strip height in pixels

    # Resize every camera panel once so mismatched rec vs. sim native resolutions align cleanly.
    resized_rows: list[tuple[str, list[np.ndarray]]] = []         # (row_prefix, [panel_0, ..., panel_{n_cam-1}])
    max_col_w = [0] * n_cam                                       # widest resized panel per column across rec & sim rows
    for prefix, row_arr in row_specs:
        panels = [_resize_panel(row_arr[c], panel_size) for c in range(n_cam)]  # resize each camera to uniform height
        for c, p in enumerate(panels):
            max_col_w[c] = max(max_col_w[c], p.shape[1])          # track column width for aligned multi-row layout
        resized_rows.append((prefix, panels))

    # Allocate the dark grey composite canvas covering the HUD bar and all camera rows.
    canvas_w = sum(max_col_w) + pad * (n_cam + 1)                 # total composite width in pixels
    canvas_h = hud_h + len(resized_rows) * (label_h + panel_size + pad) + pad  # total composite height in pixels
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(22, 22, 22))  # dark grey viewer background
    draw = ImageDraw.Draw(canvas)                                 # 2D text drawer for HUD and camera titles

    # Top HUD bar: step counter, timestamp, playback state, and controls hint.
    sec = step_idx / max(control_hz, 1e-6)                        # elapsed episode time in seconds
    state_parts = [f"t={step_idx}/{max(total_steps - 1, 0)} ({sec:.2f}s)"]  # frame counter and timestamp
    if status:                                                    # optional mode tag (e.g. "replaying" or "loop")
        state_parts.append(status)
    if paused:                                                    # prominent indicator while playback is paused
        state_parts.append("PAUSED")
    hud_text = " | ".join(state_parts) + "   [Space] pause  [q/Esc] quit"  # full HUD status line
    draw.text((pad, 5), hud_text, fill=(235, 235, 235))           # light grey HUD text

    # Draw per-camera headers and paste resized panels into aligned columns.
    for r_idx, (prefix, panels) in enumerate(resized_rows):
        y0 = hud_h + r_idx * (label_h + panel_size + pad)         # top y-coordinate of this row's label strip
        x = pad                                                   # running x-cursor across camera columns
        for c_idx, panel in enumerate(panels):
            cam_name = cameras[c_idx] if c_idx < len(cameras) else f"cam_{c_idx}"  # fallback label if fewer names than channels
            draw.text((x + 2, y0 + 2), f"{prefix}:{cam_name}", fill=(210, 210, 210))  # camera panel title
            canvas.paste(Image.fromarray(panel), (x, y0 + label_h))  # paste panel below label strip
            x += max_col_w[c_idx] + pad                           # advance cursor to next column

    return np.asarray(canvas, dtype=np.uint8)                     # (H_out, W_out, 3) uint8 RGB


class _OpenCVWindow:
    """Thin wrapper around ``cv2.imshow`` handling RGB->BGR conversion, keys, and window-close detection."""

    def __init__(self, title: str, *, cv2_mod=None):
        """Lazy-import OpenCV (unless injected for tests) and register window ``title``."""
        if cv2_mod is None:                                       # allow fake cv2 injection in headless unit tests
            import cv2                                            # lazy: headless inspect/tests never import cv2

            cv2_mod = cv2
        self._cv2 = cv2_mod                                       # OpenCV module (or test double)
        self.title = title                                        # OS window title bar string
        self._open = True                                         # tracks whether window still needs cleanup
        self._cv2.namedWindow(self.title, self._cv2.WINDOW_AUTOSIZE)  # size window automatically to canvas dimensions

    def show(self, rgb_canvas: np.ndarray, *, delay_ms: int) -> tuple[bool, bool]:
        """Display ``rgb_canvas`` (RGB uint8) and wait ``delay_ms`` -> ``(still_open, toggle_pause)``."""
        if not self._open:                                        # already closed -> signal caller to stop immediately
            return False, False
        # Convert RGB -> BGR, render frame, and poll keyboard + OS window-close button state.
        bgr = np.ascontiguousarray(rgb_canvas[..., ::-1])         # OpenCV expects BGR channel order
        self._cv2.imshow(self.title, bgr)                         # push frame to GUI window
        key = self._cv2.waitKey(max(int(delay_ms), 1)) & 0xFF     # wait >= 1ms to pump GUI events; mask to low ASCII byte
        if key in (27, ord("q"), ord("Q")):                       # Esc or q quits playback
            self.close()
            return False, False
        cv2_err = getattr(self._cv2, "error", Exception)          # exact cv2.error on real OpenCV
        try:
            visible = self._cv2.getWindowProperty(self.title, self._cv2.WND_PROP_VISIBLE)  # < 1 when window was closed via X
        except cv2_err:                                           # Qt HighGUI raises NULL guiReceiver once window is closed
            visible = 0.0
        if visible < 1:                                           # user clicked the window close button
            self._open = False
            return False, False
        return True, (key == ord(" "))                            # Space toggles pause

    def close(self) -> None:
        """Close the OpenCV window cleanly (ignoring errors if already destroyed by the user)."""
        if not self._open:                                        # idempotent: safe to call from both quit path and finally
            return
        self._open = False                                        # mark closed before destroying so re-entry is a no-op
        cv2_err = getattr(self._cv2, "error", Exception)          # exact cv2.error on real OpenCV
        try:
            self._cv2.destroyWindow(self.title)                   # request OS window teardown
            self._cv2.waitKey(1)                                  # flush GUI close event on Linux/GTK/Qt
        except cv2_err:                                           # window may already be destroyed on close button
            pass


def play_viewer(
    rgb: np.ndarray,
    *,
    cameras: Sequence[str],
    control_hz: float = 20.0,
    compare_rgb: np.ndarray | None = None,
    title: str = "KEEPER Inspect",
    panel_size: int = 320,
    source_label: str = "rec",
    window: _OpenCVWindow | None = None,
    cv2_mod=None,
) -> int:
    """Loop multi-camera playback in an OpenCV window at ``control_hz`` until closed or ``q``/``Esc``.

    Returns the total number of frames rendered before the viewer exited.
    """
    t = int(rgb.shape[0])                                         # total frames T in recorded trajectory
    if t == 0:                                                    # nothing to display
        return 0
    frame_period = 1.0 / max(control_hz, 1e-6)                    # target wall-clock seconds per frame
    win = window if window is not None else _OpenCVWindow(title, cv2_mod=cv2_mod)  # reuse live replay window if passed in
    owns_window = window is None                                  # close window on exit only if we created it

    # Loop frames at control_hz, accounting for composition time, until the user quits or closes the window.
    step = 0                                                      # current frame index in [0, T - 1]
    paused = False                                                # Space toggles pause without freezing event polling
    frames_shown = 0                                              # total rendered frames returned for telemetry/tests
    try:
        while True:
            t0 = time.perf_counter()                              # start frame timer to compensate for PIL/resize overhead
            sim_step = compare_rgb[min(step, compare_rgb.shape[0] - 1)] if compare_rgb is not None else None  # clamped sim frame
            canvas = compose_viewer_frame(
                rgb[step],
                cameras=cameras,
                step_idx=step,
                total_steps=t,
                control_hz=control_hz,
                compare_step=sim_step,
                source_label=source_label,
                panel_size=panel_size,
                paused=paused,
                status="loop",
            )
            elapsed = time.perf_counter() - t0                    # seconds spent composing this frame
            delay_ms = 30 if paused else max(int(round((frame_period - elapsed) * 1000.0)), 1)  # sleep remainder of frame period
            still_open, toggle_pause = win.show(canvas, delay_ms=delay_ms)  # display frame and poll keys/close button
            frames_shown += 1
            if not still_open:                                    # exit cleanly on q, Esc, or window close
                break
            if toggle_pause:                                      # Space pressed -> flip pause state
                paused = not paused
            if not paused:                                        # advance frame index only when playing
                step = (step + 1) % t                             # loop cleanly back to frame 0
    except KeyboardInterrupt:                                     # Ctrl-C in terminal exits playback cleanly
        pass
    finally:
        if owns_window:                                           # leave caller-owned windows for the caller's finally block
            win.close()
    return frames_shown


def _load_replay_hook(dataset: str):
    """Lazily import ``keeper.data.sources.<dataset>.replay.replay_episode``."""
    # Import simulator replay lazily so headless inspect and CPU tests never touch MuJoCo/OpenGL.
    module_name = f"keeper.data.sources.{dataset}.replay"         # conventional optional replay submodule path
    try:
        mod = importlib.import_module(module_name)                # dynamic import of dataset's simulator replay module
    except ModuleNotFoundError as e:
        if e.name not in (module_name, f"keeper.data.sources.{dataset}", "keeper.data.sources"):  # re-raise missing sim deps (e.g. mujoco)
            raise
        raise KeyError(f"dataset {dataset!r} has no simulator replay module ({module_name})") from None
    if not hasattr(mod, "replay_episode"):                        # verify expected callable entrypoint exists
        raise KeyError(f"{module_name} has no replay_episode()")
    return mod.replay_episode


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for ``python -m keeper.data.inspect``."""
    # Define dataset-agnostic inspection, visualization, and optional replay CLI flags.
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
    parser.add_argument("--viewer", action="store_true",
                        help="Open a looping multi-camera playback window (loops until closed; q/Esc quits, Space pauses).")
    parser.add_argument("--viewer-size", type=int, default=320,
                        help="Per-camera panel height in pixels for --viewer (default 320).")
    args = parser.parse_args(argv)                                # parse CLI arguments (or test argv)

    # Load the requested EpisodeData either from a direct file hook or by discovering a task/episode inside --subset.
    flip = not args.no_flip                                       # upright orientation flag passed to source plugin
    if args.file is not None:                                     # direct file inspection bypasses subset discovery
        read_file = get_data_source_hook(args.dataset, "read_file_episode")  # plugin hook for direct file reads
        episode, total_episodes, control_hz, cameras = read_file(args.file, args.episode, flip_vertical=flip)
    else:
        build_cli = get_data_source_hook(args.dataset, "build_cli_source")   # plugin hook for subset-level discovery
        source = build_cli(root=args.root, subsets=[args.subset], flip_vertical=flip)
        try:
            all_eps = source.discover_episodes()                  # deterministic sorted EpisodeMeta list
            # Group discovered episodes by task in deterministic order.
            tasks: list[tuple[str, list]] = []                    # ordered (task_name, [EpisodeMeta, ...]) list
            seen: dict[str, int] = {}                             # task_name -> index inside tasks
            for ep in all_eps:
                if ep.task not in seen:                           # allocate bucket on first sight of this task
                    seen[ep.task] = len(tasks)
                    tasks.append((ep.task, []))
                tasks[seen[ep.task]][1].append(ep)                # preserve source's episode order within task
            if not 0 <= args.task_index < len(tasks):             # validate 0-based --task-index
                raise SystemExit(f"--task-index {args.task_index} out of range [0, {len(tasks) - 1}] for {args.subset}")
            task_eps = tasks[args.task_index][1]                  # all episodes belonging to the selected task
            # Match either numeric 0-based index or exact episode_id string.
            chosen = None                                         # matched EpisodeMeta
            if str(args.episode).isdigit():                       # try 0-based positional index first for numeric args
                ep_idx = int(args.episode)
                if 0 <= ep_idx < len(task_eps):
                    chosen = task_eps[ep_idx]
            if chosen is None:                                    # fall back to exact episode_id string match (e.g. "demo_0")
                for cand in task_eps:
                    if cand.episode_id == str(args.episode):
                        chosen = cand
                        break
            if chosen is None:                                    # fail with clear CLI error if episode not found
                raise SystemExit(f"episode {args.episode!r} not found in task {tasks[args.task_index][0]!r}")
            episode = source.read_episode(chosen, load_rgb=True)  # load full episode with upright RGB frames into memory
            total_episodes = len(task_eps)                        # task episode count for summary printout
            control_hz = source.control_hz                        # env control frequency for duration & playback pacing
            cameras = tuple(source.cfg.cameras)                   # logical camera names matching rgb axis 1
        finally:
            source.close()                                        # always close source HDF5 handles once episode is in RAM

    print(format_episode_summary(episode, total_episodes=total_episodes, control_hz=control_hz, noop_eps=args.noop_eps))

    # Open the interactive viewer early if requested so simulator replay can stream live frames into the same window.
    win_title = f"KEEPER Inspect: {episode.meta.subset}/{episode.meta.task} ({episode.meta.episode_id})"  # OS window title
    live_win: _OpenCVWindow | None = _OpenCVWindow(win_title) if (args.viewer and episode.rgb is not None) else None  # shared window handle
    viewer_aborted = False                                        # True if user closed the window during live replay
    sim_rgb: np.ndarray | None = None                             # (T_sim, n_cam, H, W, 3) uint8 simulator rollout frames

    try:
        # Optional simulator replay: stream frames live into the viewer when open and capture sim_rgb for grids/GIFs/looping.
        if args.replay:
            replay_fn = _load_replay_hook(args.dataset)           # lazy simulator replay entrypoint
            on_step = None                                        # optional per-step callback returning False to abort early
            if live_win is not None and episode.rgb is not None:
                total_t = int(episode.rgb.shape[0])               # recorded episode length for clamping and HUD counter

                def _stream_step(step_idx: int, sim_frame: np.ndarray) -> bool:
                    rec_frame = episode.rgb[min(step_idx, total_t - 1)]  # type: ignore[index]  # matching recorded camera frame
                    canvas = compose_viewer_frame(                # composite recorded row above live simulator row
                        rec_frame,
                        cameras=cameras,
                        step_idx=step_idx,
                        total_steps=total_t,
                        control_hz=control_hz,
                        compare_step=sim_frame,
                        panel_size=args.viewer_size,
                        status="replaying",
                    )
                    still_open, _ = live_win.show(canvas, delay_ms=1)  # render immediately with 1ms event pump
                    return still_open                             # returning False signals replay_fn to stop early

                on_step = _stream_step                            # wire live streaming callback into simulator loop

            replay = replay_fn(episode, cameras=cameras, flip_vertical=flip, on_step=on_step)  # run closed/open-loop sim replay
            err_str = f"{replay.max_ee_pos_err:.4f} m" if replay.max_ee_pos_err is not None else "n/a"  # tracking error in meters
            print(f"[inspect] replay : steps={replay.steps}, success={replay.success}, max_ee_pos_err={err_str}")
            sim_rgb = replay.rgb                                  # (T_sim, n_cam, H, W, 3) uint8 sim frames
            viewer_aborted = bool(getattr(replay, "aborted", False))  # skip post-replay loop if user already closed window

        # Save optional static PNG contact sheet and animated side-by-side GIF artifacts.
        if args.save_grid and episode.rgb is not None:            # contact sheet with evenly spaced frames
            out = save_contact_sheet(episode.rgb, args.save_grid, cameras=cameras, compare_rgb=sim_rgb)
            print(f"[inspect] saved contact sheet -> {out}")
        if args.save_gif and episode.rgb is not None:             # animated GIF at source control_hz
            out = save_side_by_side_gif(episode.rgb, args.save_gif, fps=control_hz, stride=args.gif_stride, compare_rgb=sim_rgb)
            print(f"[inspect] saved animation -> {out}")

        # Enter smooth looping playback in the already-open viewer window unless the user aborted during replay.
        if live_win is not None and episode.rgb is not None and not viewer_aborted:
            play_viewer(
                episode.rgb,
                cameras=cameras,
                control_hz=control_hz,
                compare_rgb=sim_rgb,
                title=win_title,
                panel_size=args.viewer_size,
                window=live_win,
            )
    finally:
        if live_win is not None:                                  # always destroy OpenCV window cleanly on exit or error
            live_win.close()


if __name__ == "__main__":  # run as `uv run python -m keeper.data.inspect --file ...`
    main()
