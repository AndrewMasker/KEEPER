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
    if not cache_path.is_file():
        return False
    try:
        with h5py.File(cache_path, "r") as cf:
            if int(cf.attrs.get("cache_stride", -1)) != cache_stride:
                return False
            if str(cf.attrs.get("model_id", "")) != model_id:
                return False
            # Pre-plugin caches omitted attrs["encoder"]; validate when both sides specify it.
            cached_enc = cf.attrs.get("encoder")
            if encoder_name is not None and cached_enc is not None and str(cached_enc) != encoder_name:
                return False
            for k, v in extra_attrs.items():
                if k not in cf.attrs:
                    return False
                if isinstance(v, bool):
                    if bool(cf.attrs[k]) != v:
                        return False
                elif cf.attrs[k] != v:
                    return False
            if "data" not in cf:
                return False
            data_grp = cf["data"]
            for eid in expected_episodes:
                if eid not in data_grp:
                    return False
                for cam in cameras:
                    if f"{cam}_tokens" not in data_grp[eid]:
                        return False
        return True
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
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_name(cache_path.name + ".tmp")

    sample = episodes[0]
    with h5py.File(tmp, "w") as dst:
        dst.attrs["source"] = sample.source
        if getattr(encoder, "name", ""):
            dst.attrs["encoder"] = str(encoder.name)              # encoder plugin name, e.g. "smolvlm"
        dst.attrs["model_id"] = str(encoder.model_id)
        dst.attrs["cache_stride"] = int(cache_stride)
        dst.attrs["source_rel_path"] = sample.source_rel_path     # POSIX relative path for cross-OS SSD portability
        dst.attrs["cameras"] = ",".join(cameras)
        for k, v in extra_attrs.items():
            dst.attrs[k] = v
        data_grp = dst.create_group("data")

        for ep in episodes:
            d_dst = data_grp.create_group(ep.episode_id)
            indices = np.arange(0, ep.length, cache_stride, dtype=np.int64)
            rgb = source.read_rgb(ep, cameras, indices)           # (T_c, n_cam, H, W, 3) uint8 upright
            for cam_idx, cam in enumerate(cameras):
                chw = torch.from_numpy(np.ascontiguousarray(np.transpose(rgb[:, cam_idx], (0, 3, 1, 2))))
                chunks: list[np.ndarray] = []
                for start in range(0, chw.shape[0], batch_size):
                    toks = encoder.encode_images(chw[start : start + batch_size])  # (b, n_patches, visual_dim) raw scale
                    chunks.append(toks.detach().cpu().to(dtype=torch.float16).numpy())
                packed = np.concatenate(chunks, axis=0)                            # (T_c, n_patches, visual_dim) float16
                d_dst.create_dataset(f"{cam}_tokens", data=packed, dtype=np.float16)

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
    if cache_stride < 1:
        raise ValueError(f"cache_stride must be >= 1; got {cache_stride}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1; got {batch_size}")
    if not episodes:
        raise ValueError("episodes must be non-empty")

    active_cameras = list(source.cfg.cameras) if cameras is None else list(cameras)
    cache_root = Path(out_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    extra_attrs = source.cache_attrs() if hasattr(source, "cache_attrs") else {}

    # Group episodes by portable cache_rel_path (one HDF5 per task).
    groups: dict[Path, list[EpisodeMeta]] = {}
    for ep in episodes:
        groups.setdefault(cache_file_for_episode(cache_root, ep), []).append(ep)

    if encoder is None:                                           # lazy vision-only plugin load via registry
        dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
        enc_cfg: dict[str, Any] = {"name": encoder_name, "load_vision": True, "load_text": False}
        if model_id is not None:
            enc_cfg["model_id"] = model_id                        # optional checkpoint override for the plugin
        tag = f"{encoder_name} ({model_id})" if model_id else encoder_name
        log(f"[cache] loading frozen vision encoder {tag} on {dev}")
        encoder = build_encoder(enc_cfg).to(dev)
    active_model_id = str(encoder.model_id)
    active_encoder_name = str(getattr(encoder, "name", "")) or None

    bar = Progress("[cache]", total=max(len(groups), 1), unit="task")
    encoded_count, skipped_count = 0, 0
    for idx, (cache_path, ep_list) in enumerate(groups.items(), start=1):
        ep_ids = [ep.episode_id for ep in ep_list]
        if not overwrite and _cache_is_valid(
            cache_path,
            expected_episodes=ep_ids,
            cameras=active_cameras,
            cache_stride=cache_stride,
            model_id=active_model_id,
            encoder_name=active_encoder_name,
            extra_attrs=extra_attrs,
        ):
            skipped_count += 1
            status = "skipped"
        else:
            _encode_group(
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
            status = "encoded"
        sample = ep_list[0]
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
    cache_root = Path(out_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    active_cameras = list(source.cfg.cameras) if cameras is None else list(cameras)
    target_episodes = list(source.discover_episodes()) if episodes is None else list(episodes)
    if not target_episodes:
        raise ValueError("no episodes discovered for caching")

    subsets_summary = sorted({f"{ep.source}/{ep.subset}" for ep in target_episodes})
    log(f"[cache] {len(target_episodes)} episodes across {subsets_summary} (stride={cache_stride}) -> {cache_root}")

    if not stats_only:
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

    if not write_stats:
        return None

    fit_episodes = target_episodes if stats_episodes is None else list(stats_episodes)
    stats = compute_action_proprio_stats(source, fit_episodes, proprio_keys=source.all_proprio_keys)

    # Stream VLM stats whenever cached files exist for every episode in fit_episodes.
    caches_present = all(cache_file_for_episode(cache_root, ep).is_file() for ep in fit_episodes)
    if caches_present:
        vlm_mean, vlm_std, n_tokens = compute_vlm_token_stats(fit_episodes, cache_root, cameras=active_cameras)
        stats.vlm_mean = vlm_mean
        stats.vlm_std = vlm_std
        stats.n_vlm_tokens = n_tokens

    dest = Path(stats_out) if stats_out is not None else cache_root / "stats.json"
    saved = stats.save(dest)
    log(f"[cache] wrote portable stats -> {saved} "
        f"(subsets={stats.subsets}, action_frames={stats.n_action_frames:,}, vlm_tokens={stats.n_vlm_tokens:,})")
    return stats


def _default_cache_dir(encoder_name: str) -> str:
    """Default local cache folder for ``encoder_name`` (keeps SmolVLM's existing ``smolvlm256m`` folder)."""
    return "data/cache/smolvlm256m" if encoder_name == DEFAULT_ENCODER_NAME else f"data/cache/{encoder_name}"


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for ``python -m keeper.data.cache`` (dataset- and encoder-agnostic)."""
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
    args = parser.parse_args(argv)

    if args.no_stats and args.stats_only:
        raise SystemExit("--no-stats and --stats-only cannot be combined")

    build_cli = get_data_source_hook(args.dataset, "build_cli_source")
    source = build_cli(
        root=args.root,
        subsets=args.subsets,
        max_tasks=args.max_tasks,
        max_episodes_per_task=args.max_episodes,
        flip_vertical=not args.no_flip,
    )
    stats_episodes: list[EpisodeMeta] | None = None
    stats_source: EpisodeSource | None = None
    try:
        if args.stats_subsets is not None:
            stats_source = build_cli(
                root=args.root,
                subsets=args.stats_subsets,
                max_tasks=args.max_tasks,
                max_episodes_per_task=args.max_episodes,
                flip_vertical=not args.no_flip,
            )
            stats_episodes = stats_source.discover_episodes()

        out_dir = resolve_data_path(args.out, ENV_CACHE_DIR, _default_cache_dir(args.encoder))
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
        source.close()
        if stats_source is not None:
            stats_source.close()


if __name__ == "__main__":  # run as `uv run python -m keeper.data.cache --suites libero_spatial`
    main()
