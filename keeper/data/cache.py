"""Offline SmolVLM-256M visual token caching and dataset stats builder for LIBERO.

Separate from downloading (keeper/download.py) and inspection
(keeper/data/inspect.py): runs frozen ``SmolVLM(load_vision=True,
load_text=False)`` over local LIBERO HDF5 demos and writes:

1. One resumable per-task HDF5 token cache under ``<out>/<suite>/<task>_tokens.h5``::

       attrs["model_id"]         "HuggingFaceTB/SmolVLM-256M-Instruct"
       attrs["cache_stride"]     1 (default; every env frame cached)
       attrs["flip_vertical"]    True (upright, un-mirrored frames)
       attrs["source_rel_path"]  POSIX relative path "<suite>/<task>_demo.hdf5"
       data/demo_0/
         agentview_tokens        (T_cached, 64, 576) float16 raw projector scale
         eye_in_hand_tokens      (T_cached, 64, 576) float16 raw projector scale

2. Portable UTF-8 ``<out>/stats.json`` containing exact action ``q01``/``q99``
   quantiles, per-field proprioception mean/std across all 4 standard fields
   (``ee_pos``, ``ee_ori``, ``gripper_states``, ``joint_states``), and
   streaming float64 per-channel ``(vlm_mean, vlm_std)`` across all cached
   visual tokens.

No host-specific absolute paths are written inside the cache or ``stats.json``,
so an external SSD cache moves cleanly across Linux, macOS, and Windows.

Examples::

    # Cache tokens and compute stats.json for libero_spatial:
    uv run python -m keeper.data.cache --root /mnt/ssd/libero --out /mnt/ssd/cache --suites libero_spatial

    # Compute action & proprio stats.json only (no SmolVLM forward passes):
    uv run python -m keeper.data.cache --root /mnt/ssd/libero --out /mnt/ssd/cache --suites libero_90 --stats-only
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch

from keeper.data.config import (
    CAMERA_HDF5_KEYS,
    DEFAULT_CAMERAS,
    DEFAULT_PROPRIO_KEYS,
    ENV_CACHE_DIR,
    ENV_DATA_ROOT,
    LIBERO_SUITES,
    resolve_data_path,
)
from keeper.data.datasets import cache_file_for_task
from keeper.data.libero import TaskFileInfo, discover_task_files, list_demo_keys, orient_libero_frame
from keeper.data.stats import LiberoStats, RunningChannelStats, compute_action_proprio_stats
from keeper.download import expand_suite_names
from keeper.encoders.config import SMOLVLM_MODEL_ID, SmolVLMConfig
from keeper.progress import Progress, log


def _cache_is_valid(
    cache_path: Path,
    *,
    expected_demos: list[str],
    cameras: Sequence[str],
    cache_stride: int,
    model_id: str,
    flip_vertical: bool,
) -> bool:
    """True if ``cache_path`` already holds a complete cache matching the requested settings."""
    if not cache_path.is_file():
        return False
    try:
        with h5py.File(cache_path, "r") as cf:
            if int(cf.attrs.get("cache_stride", -1)) != cache_stride:
                return False
            if str(cf.attrs.get("model_id", "")) != model_id:
                return False
            if bool(cf.attrs.get("flip_vertical", False)) != flip_vertical:
                return False
            if "data" not in cf:
                return False
            data_grp = cf["data"]
            for dk in expected_demos:
                if dk not in data_grp:
                    return False
                for cam in cameras:
                    if f"{cam}_tokens" not in data_grp[dk]:
                        return False
        return True
    except OSError:                                               # corrupt / unreadable HDF5 -> rebuild
        return False


def _encode_task_file(
    info: TaskFileInfo,
    cache_path: Path,
    *,
    encoder: Any,
    cameras: Sequence[str],
    cache_stride: int,
    flip_vertical: bool,
    batch_size: int,
    max_demos_per_task: int | None,
) -> None:
    """Encode every demo in ``info.path`` and atomically write ``cache_path`` (float16 raw tokens)."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_name(cache_path.name + ".tmp")

    with h5py.File(info.path, "r") as src, h5py.File(tmp, "w") as dst:
        dst.attrs["model_id"] = str(encoder.model_id)
        dst.attrs["cache_stride"] = int(cache_stride)
        dst.attrs["flip_vertical"] = bool(flip_vertical)
        dst.attrs["source_rel_path"] = info.rel_path              # POSIX relative path for cross-OS SSD portability
        dst.attrs["cameras"] = ",".join(cameras)
        data_grp = dst.create_group("data")

        demos = list_demo_keys(src)
        if max_demos_per_task is not None:
            demos = demos[:max_demos_per_task]

        for dk in demos:
            obs_grp = src["data"][dk]["obs"]
            d_dst = data_grp.create_group(dk)
            for cam in cameras:
                h5_key = CAMERA_HDF5_KEYS[cam]
                if h5_key not in obs_grp:
                    raise KeyError(f"{info.path}/{dk}: missing camera {h5_key!r}")
                raw = np.asarray(obs_grp[h5_key][::cache_stride], dtype=np.uint8)  # (T_c, H, W, 3)
                raw = orient_libero_frame(raw, flip_vertical=flip_vertical)
                # (T_c, H, W, 3) -> (T_c, 3, H, W) uint8 and encode in mini-batches.
                chw = torch.from_numpy(np.ascontiguousarray(np.transpose(raw, (0, 3, 1, 2))))
                chunks: list[np.ndarray] = []
                for start in range(0, chw.shape[0], batch_size):
                    toks = encoder.encode_images(chw[start : start + batch_size])  # (b, 64, 576) raw projector scale
                    chunks.append(toks.detach().cpu().to(dtype=torch.float16).numpy())
                packed = np.concatenate(chunks, axis=0)                            # (T_c, 64, 576) float16
                d_dst.create_dataset(f"{cam}_tokens", data=packed, dtype=np.float16)

    tmp.replace(cache_path)                                       # atomic commit on local disk or external SSD


def _accumulate_vlm_stats(
    task_files: Sequence[TaskFileInfo],
    cache_root: Path,
    *,
    cameras: Sequence[str],
    max_demos_per_task: int | None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Stream float64 per-channel ``(vlm_mean, vlm_std, n_tokens)`` across all cached task files."""
    acc: RunningChannelStats | None = None
    for info in task_files:
        cache_path = cache_file_for_task(cache_root, info.suite, info.task)
        with h5py.File(cache_path, "r") as cf:
            demos = list_demo_keys(cf)
            if max_demos_per_task is not None:
                demos = demos[:max_demos_per_task]
            for dk in demos:
                dgrp = cf["data"][dk]
                for cam in cameras:
                    arr = np.asarray(dgrp[f"{cam}_tokens"][()], dtype=np.float32)  # (T_c, 64, 576)
                    if acc is None:
                        acc = RunningChannelStats(arr.shape[-1])
                    acc.update(arr)
    if acc is None:
        raise ValueError("no cached visual tokens found to compute VLM stats")
    mean, std = acc.finalize()
    return mean, std, acc.count


def build_token_cache(
    root: str | Path,
    out_dir: str | Path,
    suites: Sequence[str],
    *,
    cameras: Sequence[str] = DEFAULT_CAMERAS,
    cache_stride: int = 1,
    flip_vertical: bool = True,
    batch_size: int = 64,
    model_id: str = SMOLVLM_MODEL_ID,
    device: str | torch.device = "auto",
    max_tasks: int | None = None,
    max_demos_per_task: int | None = None,
    overwrite: bool = False,
    stats_only: bool = False,
    encoder: Any | None = None,
) -> LiberoStats:
    """Cache SmolVLM visual tokens per task (unless ``stats_only``) and write ``<out_dir>/stats.json``."""
    if cache_stride < 1:
        raise ValueError(f"cache_stride must be >= 1; got {cache_stride}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1; got {batch_size}")

    resolved_suites = expand_suite_names(suites)
    root_path = Path(root)
    cache_root = Path(out_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    task_files = discover_task_files(root_path, resolved_suites, max_tasks=max_tasks)
    log(f"[cache] {len(task_files)} task files across {resolved_suites} (stride={cache_stride}) -> {cache_root}")

    # Always compute exact action quantiles + per-field proprio stats for all 4 standard fields.
    stats = compute_action_proprio_stats(
        task_files,
        proprio_keys=DEFAULT_PROPRIO_KEYS,
        max_demos_per_task=max_demos_per_task,
    )

    if not stats_only:
        if encoder is None:                                       # lazy SmolVLM load: vision_model + connector only (~93M)
            from keeper.encoders.smolvlm import SmolVLM

            dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
            log(f"[cache] loading frozen vision encoder {model_id} on {dev}")
            encoder = SmolVLM(SmolVLMConfig(model_id=model_id, load_vision=True, load_text=False)).to(dev)
        active_model_id = str(encoder.model_id)

        bar = Progress("[cache]", total=max(len(task_files), 1), unit="task")
        encoded_count, skipped_count = 0, 0
        for idx, info in enumerate(task_files, start=1):
            cache_path = cache_file_for_task(cache_root, info.suite, info.task)
            with h5py.File(info.path, "r") as src:
                demos = list_demo_keys(src)
                if max_demos_per_task is not None:
                    demos = demos[:max_demos_per_task]
            if not overwrite and _cache_is_valid(
                cache_path,
                expected_demos=demos,
                cameras=cameras,
                cache_stride=cache_stride,
                model_id=active_model_id,
                flip_vertical=flip_vertical,
            ):
                skipped_count += 1
                status = "skipped"
            else:
                _encode_task_file(
                    info,
                    cache_path,
                    encoder=encoder,
                    cameras=cameras,
                    cache_stride=cache_stride,
                    flip_vertical=flip_vertical,
                    batch_size=batch_size,
                    max_demos_per_task=max_demos_per_task,
                )
                encoded_count += 1
                status = "encoded"
            bar.update(idx, f"{idx}/{len(task_files)} {info.suite}/{info.task} ({status})")
        bar.finish(f"{encoded_count} encoded, {skipped_count} skipped")

        vlm_mean, vlm_std, n_tokens = _accumulate_vlm_stats(
            task_files,
            cache_root,
            cameras=cameras,
            max_demos_per_task=max_demos_per_task,
        )
        stats.vlm_mean = vlm_mean
        stats.vlm_std = vlm_std
        stats.n_vlm_tokens = n_tokens

    stats_path = stats.save(cache_root / "stats.json")
    log(f"[cache] wrote portable stats -> {stats_path} (action_frames={stats.n_action_frames:,}, vlm_tokens={stats.n_vlm_tokens:,})")
    return stats


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for ``python -m keeper.data.cache``."""
    parser = argparse.ArgumentParser(description="Build offline SmolVLM-256M token cache and stats.json for LIBERO.")
    parser.add_argument("--root", default=None, help=f"LIBERO HDF5 root (defaults to ${ENV_DATA_ROOT} or data/libero).")
    parser.add_argument("--out", default=None, help=f"Cache output directory (defaults to ${ENV_CACHE_DIR} or data/cache/smolvlm256m).")
    parser.add_argument("--suites", nargs="+", default=["libero_90"], choices=LIBERO_SUITES + ("target", "all"),
                        help="LIBERO suite(s) to cache.")
    parser.add_argument("--stride", type=int, default=1, help="Frame stride for cached tokens (default 1 = every frame).")
    parser.add_argument("--batch-size", type=int, default=64, help="Images per SmolVLM vision batch.")
    parser.add_argument("--model-id", default=SMOLVLM_MODEL_ID, help="HuggingFace SmolVLM model ID.")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"), help="Target device.")
    parser.add_argument("--max-tasks", type=int, default=None, help="Cap tasks per suite (smoke tests).")
    parser.add_argument("--max-demos", type=int, default=None, help="Cap demos per task (smoke tests).")
    parser.add_argument("--overwrite", action="store_true", help="Re-encode tasks even if a valid cache already exists.")
    parser.add_argument("--stats-only", action="store_true", help="Compute action/proprio stats.json only without encoding images.")
    parser.add_argument("--no-flip", action="store_true", help="Disable vertical flip (raw OpenGL orientation).")
    args = parser.parse_args(argv)

    root = resolve_data_path(args.root, ENV_DATA_ROOT, "data/libero")
    out_dir = resolve_data_path(args.out, ENV_CACHE_DIR, "data/cache/smolvlm256m")
    build_token_cache(
        root=root,
        out_dir=out_dir,
        suites=args.suites,
        cache_stride=args.stride,
        flip_vertical=not args.no_flip,
        batch_size=args.batch_size,
        model_id=args.model_id,
        device=args.device,
        max_tasks=args.max_tasks,
        max_demos_per_task=args.max_demos,
        overwrite=args.overwrite,
        stats_only=args.stats_only,
    )


if __name__ == "__main__":  # run as `uv run python -m keeper.data.cache --suites libero_spatial`
    main()
