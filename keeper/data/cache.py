"""Dataset- and encoder-agnostic offline visual token caching and train-split stats builder.

Operates strictly through the ``EpisodeSource`` and ``VLMEncoder`` protocols
(never imports concrete plugins under ``keeper.data.sources.*`` or
``keeper.encoders.<name>`` directly): loads the requested frozen vision
encoder via ``keeper.registry.build_encoder`` and writes:

1. Resumable per-task HDF5 token caches under
   ``<out>/<source>/<subset>/<task>_tokens.h5`` (via ``EpisodeMeta.cache_rel_path``)::

       attrs["source"]           dataset plugin name, e.g. "libero"
       attrs["encoder"]          encoder plugin name, e.g. "smolvlm"
       attrs["model_id"]         checkpoint ID, e.g. "HuggingFaceTB/SmolVLM-256M-Instruct"
       attrs["cache_stride"]     1 (default; every env frame cached)
       attrs["source_rel_path"]  POSIX relative path under data root
       attrs["cameras"]          comma-separated logical camera names
       data/<episode_id>/
         <cam>_tokens            (T_cached, n_patches, d_vlm) float16 raw projector scale

2. Portable UTF-8 ``stats.json`` (written strictly over ``stats_episodes`` so
   held-out validation suites/episodes never contaminate normalization stats).

No host-specific absolute paths are written inside the cache or ``stats.json``,
so an external SSD cache moves cleanly across Linux, macOS, and Windows.

Examples::

    # Cache all LIBERO suites once with the default SmolVLM encoder without writing mixed stats.json:
    uv run python -m keeper.data.cache --root /mnt/ssd/libero --out /mnt/ssd/cache --suites all --no-stats

    # Compute train-only stats.json for Stage-1 LIBERO-90 (reuses cached tokens, zero GPU encode):
    uv run python -m keeper.data.cache --root /mnt/ssd/libero --out /mnt/ssd/cache --suites libero_90 --stats-only

    # Or cache + write train-only stats in one command (swap --encoder / --model-id for another VLM):
    uv run python -m keeper.data.cache --encoder smolvlm --root /mnt/ssd/libero --out /mnt/ssd/cache --suites all --stats-suites libero_90
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch

from keeper.data.base import EpisodeMeta, EpisodeSource, cache_file_for_episode
from keeper.data.config import ENV_CACHE_DIR, resolve_data_path
from keeper.data.stats import DatasetStats, compute_action_proprio_stats, compute_vlm_token_stats
from keeper.encoders.base import VLMEncoder
from keeper.progress import Progress, log
from keeper.registry import build_encoder, get_data_source_hook

DEFAULT_ENCODER_NAME = "smolvlm"                                  # default VLM plugin under keeper/encoders/


def _cache_is_valid(
    cache_path: Path,
    *,
    expected_episodes: Sequence[str],
    cameras: Sequence[str],
    cache_stride: int,
    model_id: str,
    encoder_name: str | None = None,
    extra_attrs: Mapping[str, Any],
) -> bool:
    """True if ``cache_path`` already holds a complete cache matching the requested settings."""
    if not cache_path.is_file():                                  # missing cache file -> needs encoding
        return False
    try:
        # Audit HDF5 header attributes and verify every expected episode/camera dataset is present.
        with h5py.File(cache_path, "r") as cf:                    # open read-only to check completeness
            if int(cf.attrs.get("cache_stride", -1)) != cache_stride:  # stride mismatch -> stale cache
                return False
            if str(cf.attrs.get("model_id", "")) != model_id:     # different checkpoint ID -> must re-encode
                return False
            # Pre-plugin caches omitted attrs["encoder"]; validate when both sides specify it.
            cached_enc = cf.attrs.get("encoder")                  # optional encoder plugin name stored in header
            if encoder_name is not None and cached_enc is not None and str(cached_enc) != encoder_name:
                return False
            for k, v in extra_attrs.items():                      # verify source-specific preprocessing attrs (e.g. flip_vertical)
                if k not in cf.attrs:                             # missing required source attr -> rebuild
                    return False
                if isinstance(v, bool):                           # cast NumPy bool_ to Python bool before comparing
                    if bool(cf.attrs[k]) != v:
                        return False
                elif cf.attrs[k] != v:                            # non-bool attr mismatch -> rebuild
                    return False
            if "data" not in cf:                                  # missing top-level episode group -> corrupt/incomplete
                return False
            data_grp = cf["data"]                                 # per-episode group container
            for eid in expected_episodes:
                if eid not in data_grp:                           # missing episode -> rebuild full task file
                    return False
                for cam in cameras:
                    if f"{cam}_tokens" not in data_grp[eid]:      # missing camera dataset -> rebuild
                        return False
        return True                                               # every attribute, episode, and camera matched
    except OSError:                                               # corrupt / unreadable HDF5 -> rebuild
        return False


def _encode_group(
    source: EpisodeSource,
    episodes: Sequence[EpisodeMeta],
    cache_path: Path,
    *,
    encoder: VLMEncoder,
    cameras: Sequence[str],
    cache_stride: int,
    batch_size: int,
    extra_attrs: Mapping[str, Any],
) -> None:
    """Encode every episode mapped to ``cache_path`` and atomically commit ``float16`` raw tokens."""
    # Stage writes into a sibling .tmp HDF5 so crashes never leave a partially written cache file.
    cache_path.parent.mkdir(parents=True, exist_ok=True)          # create <out>/<source>/<subset>/ if needed
    tmp = cache_path.with_name(cache_path.name + ".tmp")          # same directory keeps atomic rename on one filesystem

    sample = episodes[0]                                          # representative episode for task-level provenance attrs
    with h5py.File(tmp, "w") as dst:                              # create temporary HDF5 file
        # Write portable file-level provenance and validation attributes (no host-specific absolute paths).
        dst.attrs["source"] = sample.source                       # dataset plugin name, e.g. "libero"
        if getattr(encoder, "name", ""):
            dst.attrs["encoder"] = str(encoder.name)              # encoder plugin name, e.g. "smolvlm"
        dst.attrs["model_id"] = str(encoder.model_id)             # frozen vision checkpoint identifier
        dst.attrs["cache_stride"] = int(cache_stride)             # env-step stride between cached frames
        dst.attrs["source_rel_path"] = sample.source_rel_path     # POSIX relative path for cross-OS SSD portability
        dst.attrs["cameras"] = ",".join(cameras)                  # ordered logical camera names cached below
        for k, v in extra_attrs.items():                          # source-specific preprocessing attrs (e.g. flip_vertical)
            dst.attrs[k] = v
        data_grp = dst.create_group("data")                       # top-level group holding per-episode subgroups

        # Read upright RGB frames per episode and stream mini-batches through the frozen vision encoder.
        for ep in episodes:
            d_dst = data_grp.create_group(ep.episode_id)          # subgroup data/<episode_id>/
            indices = np.arange(0, ep.length, cache_stride, dtype=np.int64)  # (T_c,) strided env step indices
            rgb = source.read_rgb(ep, cameras, indices)           # (T_c, n_cam, H, W, 3) uint8 upright RGB
            for cam_idx, cam in enumerate(cameras):
                chw = torch.from_numpy(np.ascontiguousarray(np.transpose(rgb[:, cam_idx], (0, 3, 1, 2))))  # (T_c, 3, H, W) uint8 NCHW
                chunks: list[np.ndarray] = []                     # per-batch float16 token chunks on CPU
                for start in range(0, chw.shape[0], batch_size):  # slice into GPU-friendly mini-batches
                    toks = encoder.encode_images(chw[start : start + batch_size])  # (b, n_patches, visual_dim) raw projector scale
                    chunks.append(toks.detach().cpu().to(dtype=torch.float16).numpy())  # store compact float16 on CPU
                packed = np.concatenate(chunks, axis=0)                            # (T_c, n_patches, visual_dim) float16
                d_dst.create_dataset(f"{cam}_tokens", data=packed, dtype=np.float16)  # write raw projector tokens for this camera

    tmp.replace(cache_path)                                       # atomic commit on local disk or external SSD


def cache_tokens(
    source: EpisodeSource,
    episodes: Sequence[EpisodeMeta],
    out_dir: str | Path,
    *,
    cameras: Sequence[str] | None = None,
    cache_stride: int = 1,
    batch_size: int = 64,
    encoder_name: str = DEFAULT_ENCODER_NAME,
    model_id: str | None = None,
    device: str | torch.device = "auto",
    overwrite: bool = False,
    encoder: VLMEncoder | None = None,
) -> tuple[int, int]:
    """Encode ``episodes`` from any ``EpisodeSource`` using any ``VLMEncoder`` into resumable per-task HDF5 caches.

    Returns ``(encoded_files, skipped_files)``.
    """
    if cache_stride < 1:                                          # guard non-positive stride
        raise ValueError(f"cache_stride must be >= 1; got {cache_stride}")
    if batch_size < 1:                                            # guard non-positive encoder batch size
        raise ValueError(f"batch_size must be >= 1; got {batch_size}")
    if not episodes:                                              # nothing to encode
        raise ValueError("episodes must be non-empty")

    # Resolve camera list, output directory, and group episodes into one HDF5 file per task.
    active_cameras = list(source.cfg.cameras) if cameras is None else list(cameras)  # cameras to encode
    cache_root = Path(out_dir)                                    # root cache directory
    cache_root.mkdir(parents=True, exist_ok=True)                 # ensure root exists before writing
    extra_attrs = source.cache_attrs() if hasattr(source, "cache_attrs") else {}  # source-specific validation attrs

    # Group episodes by portable cache_rel_path (one HDF5 per task).
    groups: dict[Path, list[EpisodeMeta]] = {}                    # cache_path -> episodes belonging to that task file
    for ep in episodes:
        groups.setdefault(cache_file_for_episode(cache_root, ep), []).append(ep)

    # Lazily build the frozen vision-only encoder via registry unless a caller/test injected one.
    if encoder is None:                                           # lazy vision-only plugin load via registry
        dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))  # resolve auto device
        enc_cfg: dict[str, Any] = {"name": encoder_name, "load_vision": True, "load_text": False}  # skip text LM to save VRAM
        if model_id is not None:
            enc_cfg["model_id"] = model_id                        # optional checkpoint override for the plugin
        tag = f"{encoder_name} ({model_id})" if model_id else encoder_name  # human-readable label for progress log
        log(f"[cache] loading frozen vision encoder {tag} on {dev}")
        encoder = build_encoder(enc_cfg).to(dev)                  # instantiate and move frozen vision encoder to target device
    active_model_id = str(encoder.model_id)                       # exact checkpoint ID stamped into HDF5 attrs
    active_encoder_name = str(getattr(encoder, "name", "")) or None  # plugin name stamped into HDF5 attrs

    # Walk each task file, skipping complete valid caches for resumability unless overwrite=True.
    bar = Progress("[cache]", total=max(len(groups), 1), unit="task")  # ETA progress bar over task HDF5 files
    encoded_count, skipped_count = 0, 0                           # summary counters returned to caller
    for idx, (cache_path, ep_list) in enumerate(groups.items(), start=1):
        ep_ids = [ep.episode_id for ep in ep_list]                # expected episode keys in this task file
        if not overwrite and _cache_is_valid(                     # skip already-complete valid caches on resume
            cache_path,
            expected_episodes=ep_ids,
            cameras=active_cameras,
            cache_stride=cache_stride,
            model_id=active_model_id,
            encoder_name=active_encoder_name,
            extra_attrs=extra_attrs,
        ):
            skipped_count += 1
            status = "skipped"                                    # progress label for reused task file
        else:
            _encode_group(                                        # encode all episodes in this task and atomically commit HDF5
                source,
                ep_list,
                cache_path,
                encoder=encoder,
                cameras=active_cameras,
                cache_stride=cache_stride,
                batch_size=batch_size,
                extra_attrs=extra_attrs,
            )
            encoded_count += 1
            status = "encoded"                                    # progress label for freshly encoded task file
        sample = ep_list[0]                                       # representative metadata for status line
        bar.update(idx, f"{idx}/{len(groups)} {sample.source}/{sample.subset}/{sample.task} ({status})")
    bar.finish(f"{encoded_count} encoded, {skipped_count} skipped")
    return encoded_count, skipped_count


def build_token_cache(
    source: EpisodeSource,
    out_dir: str | Path,
    *,
    episodes: Sequence[EpisodeMeta] | None = None,
    stats_episodes: Sequence[EpisodeMeta] | None = None,
    cameras: Sequence[str] | None = None,
    cache_stride: int = 1,
    batch_size: int = 64,
    encoder_name: str = DEFAULT_ENCODER_NAME,
    model_id: str | None = None,
    device: str | torch.device = "auto",
    overwrite: bool = False,
    stats_only: bool = False,
    write_stats: bool = True,
    stats_out: str | Path | None = None,
    encoder: VLMEncoder | None = None,
) -> DatasetStats | None:
    """Cache visual tokens (unless ``stats_only``) and optionally write train-scoped ``stats.json``.

    Separating ``episodes`` (which trajectories get cached) from
    ``stats_episodes`` (which trajectories fit ``stats.json``) lets you cache
    all suites once while fitting normalization stats strictly on training
    splits. When ``stats_only=True``, if cached token files already exist for
    ``stats_episodes`` under ``out_dir``, their ``(vlm_mean, vlm_std)`` are
    streamed automatically without loading the vision encoder.
    """
    # Discover target episodes to cache and log a concise scope summary.
    cache_root = Path(out_dir)                                    # root directory for task HDF5 caches and stats.json
    cache_root.mkdir(parents=True, exist_ok=True)                 # create cache directory tree if needed
    active_cameras = list(source.cfg.cameras) if cameras is None else list(cameras)  # cameras to cache & summarize
    target_episodes = list(source.discover_episodes()) if episodes is None else list(episodes)  # episodes slated for caching
    if not target_episodes:                                       # fail loudly on empty discovery
        raise ValueError("no episodes discovered for caching")

    subsets_summary = sorted({f"{ep.source}/{ep.subset}" for ep in target_episodes})  # unique subsets covered by this run
    log(f"[cache] {len(target_episodes)} episodes across {subsets_summary} (stride={cache_stride}) -> {cache_root}")

    if not stats_only:                                            # encode visual tokens unless caller asked for stats-only recompute
        cache_tokens(
            source,
            target_episodes,
            cache_root,
            cameras=active_cameras,
            cache_stride=cache_stride,
            batch_size=batch_size,
            encoder_name=encoder_name,
            model_id=model_id,
            device=device,
            overwrite=overwrite,
            encoder=encoder,
        )

    if not write_stats:                                           # caching-only mode (e.g. caching all suites before fitting train-only stats)
        return None

    # Fit action quantiles, per-field proprio stats, and (when caches exist) VLM token stats strictly on fit_episodes.
    fit_episodes = target_episodes if stats_episodes is None else list(stats_episodes)  # train-scoped episodes for normalization stats
    stats = compute_action_proprio_stats(source, fit_episodes, proprio_keys=source.all_proprio_keys)  # fit all source proprio fields once

    # Stream VLM stats whenever cached files exist for every episode in fit_episodes.
    caches_present = all(cache_file_for_episode(cache_root, ep).is_file() for ep in fit_episodes)  # True if all train caches are on disk
    if caches_present:
        vlm_mean, vlm_std, n_tokens = compute_vlm_token_stats(fit_episodes, cache_root, cameras=active_cameras)  # float64 Chan pass over cached HDF5s
        stats.vlm_mean = vlm_mean                                 # (d_vlm,) float32 mean of raw projector tokens
        stats.vlm_std = vlm_std                                   # (d_vlm,) float32 std of raw projector tokens
        stats.n_vlm_tokens = n_tokens                             # total cached visual tokens included

    dest = Path(stats_out) if stats_out is not None else cache_root / "stats.json"  # default portable stats path inside cache_root
    saved = stats.save(dest)                                      # atomic UTF-8 JSON write
    log(f"[cache] wrote portable stats -> {saved} "
        f"(subsets={stats.subsets}, action_frames={stats.n_action_frames:,}, vlm_tokens={stats.n_vlm_tokens:,})")
    return stats


def _default_cache_dir(encoder_name: str) -> str:
    """Default local cache folder for ``encoder_name`` (keeps SmolVLM's existing ``smolvlm256m`` folder)."""
    return "data/cache/smolvlm256m" if encoder_name == DEFAULT_ENCODER_NAME else f"data/cache/{encoder_name}"  # preserve existing SmolVLM path


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for ``python -m keeper.data.cache`` (dataset- and encoder-agnostic)."""
    # Define dataset- and encoder-agnostic CLI flags.
    parser = argparse.ArgumentParser(description="Build offline VLM visual token cache and portable stats.json.")
    parser.add_argument("--dataset", default="libero", help="Dataset source plugin under keeper/data/sources/ (default: libero).")
    parser.add_argument("--encoder", default=DEFAULT_ENCODER_NAME,
                        help=f"Encoder plugin under keeper/encoders/ (default: {DEFAULT_ENCODER_NAME}).")
    parser.add_argument("--root", default=None, help="Dataset root directory (defaults to $KEEPER_DATA_ROOT or source default).")
    parser.add_argument("--out", default=None,
                        help=f"Cache output directory (defaults to ${ENV_CACHE_DIR} or data/cache/<encoder>).")
    parser.add_argument("--subsets", "--suites", dest="subsets", nargs="+", default=None,
                        help="Subset(s)/suite(s) to cache (e.g. libero_90, target, all).")
    parser.add_argument("--stats-subsets", "--stats-suites", dest="stats_subsets", nargs="+", default=None,
                        help="Optional training-only subset(s) to fit stats.json on (defaults to --subsets).")
    parser.add_argument("--stats-out", default=None, help="Optional custom output path for stats.json (defaults to <out>/stats.json).")
    parser.add_argument("--no-stats", action="store_true", help="Cache visual tokens only without writing stats.json.")
    parser.add_argument("--stats-only", action="store_true", help="Compute stats.json only (reuses existing cached tokens if present).")
    parser.add_argument("--stride", type=int, default=1, help="Frame stride for cached tokens (default 1 = every frame).")
    parser.add_argument("--batch-size", type=int, default=64, help="Images per vision encoder batch.")
    parser.add_argument("--model-id", default=None,
                        help="Optional model ID override for the selected encoder plugin (defaults to the plugin's default).")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"), help="Target device.")
    parser.add_argument("--max-tasks", type=int, default=None, help="Cap tasks per subset (smoke tests).")
    parser.add_argument("--max-episodes", "--max-demos", dest="max_episodes", type=int, default=None,
                        help="Cap episodes per task (smoke tests).")
    parser.add_argument("--overwrite", action="store_true", help="Re-encode tasks even if a valid cache already exists.")
    parser.add_argument("--no-flip", action="store_true", help="Disable source vertical flip (for sources that support it).")
    args = parser.parse_args(argv)                                # parse CLI arguments (or test argv)

    if args.no_stats and args.stats_only:                         # mutually exclusive flags
        raise SystemExit("--no-stats and --stats-only cannot be combined")

    # Dynamically construct the dataset source plugin (and optional separate train-only stats source) via registry.
    build_cli = get_data_source_hook(args.dataset, "build_cli_source")  # plugin hook constructing EpisodeSource from CLI flags
    source = build_cli(
        root=args.root,
        subsets=args.subsets,
        max_tasks=args.max_tasks,
        max_episodes_per_task=args.max_episodes,
        flip_vertical=not args.no_flip,
    )
    stats_episodes: list[EpisodeMeta] | None = None               # None -> fit stats on the same episodes being cached
    stats_source: EpisodeSource | None = None                     # separate handle when --stats-subsets narrows stats scope
    try:
        if args.stats_subsets is not None:                        # discover separate train-only episodes for stats.json
            stats_source = build_cli(
                root=args.root,
                subsets=args.stats_subsets,
                max_tasks=args.max_tasks,
                max_episodes_per_task=args.max_episodes,
                flip_vertical=not args.no_flip,
            )
            stats_episodes = stats_source.discover_episodes()     # train-only EpisodeMeta list

        out_dir = resolve_data_path(args.out, ENV_CACHE_DIR, _default_cache_dir(args.encoder))  # CLI > env var > default folder
        build_token_cache(
            source,
            out_dir=out_dir,
            stats_episodes=stats_episodes,
            cache_stride=args.stride,
            batch_size=args.batch_size,
            encoder_name=args.encoder,
            model_id=args.model_id,
            device=args.device,
            overwrite=args.overwrite,
            stats_only=args.stats_only,
            write_stats=not args.no_stats,
            stats_out=args.stats_out,
        )
    finally:
        source.close()                                            # always close raw dataset handles
        if stats_source is not None:
            stats_source.close()                                  # close secondary stats source handle if opened


if __name__ == "__main__":  # run as `uv run python -m keeper.data.cache --suites libero_spatial`
    main()
