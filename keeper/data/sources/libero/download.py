"""Resumable HuggingFace downloader for standard LIBERO HDF5 suites.

Dispatched automatically by ``python -m keeper.download --dataset libero ...``
using the generic HTTP Range resume helper in ``keeper/download.py``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

from keeper.data.config import ENV_DATA_ROOT, resolve_data_path
from keeper.download import _remaining_file_bytes, _request, download_file, fmt_bytes_pair
from keeper.progress import Progress, log, stage
from .config import LIBERO_SUITES, TARGET_SUITES

DEFAULT_HF_REPO = "yifengzhu-hf/LIBERO-datasets"                 # official LIBERO author's HuggingFace HDF5 mirror
DEFAULT_HF_BASE = "https://huggingface.co"                       # overridden by tests with a local HTTP server


@dataclass(frozen=True)
class RemoteHDF5:
    """One remote LIBERO HDF5 task file discovered from HuggingFace's tree API."""

    suite: str                                                    # LIBERO suite name (e.g. "libero_spatial")
    rel_path: str                                                 # POSIX relative path "<suite>/<filename>.hdf5"
    size: int                                                     # remote file size in bytes (0 if unknown)


def expand_suite_names(names: Sequence[str]) -> list[str]:
    """Expand suite names and aliases (``"all"``, ``"target"``) into a deduplicated ordered list."""
    # Expand shorthand aliases while preserving user order and removing duplicates.
    out: list[str] = []                                           # deduplicated ordered list of concrete suite names
    for name in names:                                            # inspect each requested suite name or alias
        if name == "all":                                         # expand to every standard LIBERO suite
            items = LIBERO_SUITES                                 # all 5 LIBERO benchmark suites
        elif name == "target":                                    # expand to the 4 Stage-2/3 target evaluation suites
            items = TARGET_SUITES                                 # spatial, object, goal, and 10
        elif name in LIBERO_SUITES:                               # single canonical suite name
            items = (name,)                                       # wrap as 1-tuple for uniform deduplication below
        else:
            raise ValueError(f"unknown suite {name!r}; expected one of {LIBERO_SUITES + ('target', 'all')}")
        for s in items:                                           # append unseen suites without reordering earlier entries
            if s not in out:                                      # keep first occurrence only
                out.append(s)                                     # record unique suite name
    return out


def list_remote_hdf5s(
    suites: Sequence[str],
    *,
    repo_id: str = DEFAULT_HF_REPO,
    base_url: str = DEFAULT_HF_BASE,
    max_tasks: int | None = None,
    timeout: float = 30.0,
) -> list[RemoteHDF5]:
    """Query HuggingFace's dataset tree API for all ``*.hdf5`` files in ``suites``."""
    # Query the HuggingFace tree endpoint per suite and collect sorted HDF5 descriptors.
    base = base_url.rstrip("/")                                   # strip trailing slash before joining API path segments
    files: list[RemoteHDF5] = []                                  # accumulated descriptors across all requested suites
    for suite in suites:                                          # each suite is a top-level folder in the HF dataset repo
        api_url = f"{base}/api/datasets/{repo_id}/tree/main/{quote(suite)}"  # HF JSON tree listing endpoint for this suite
        with urlopen(_request(api_url), timeout=timeout) as resp:  # fetch folder metadata (attaching HF_TOKEN if set)
            entries = json.loads(resp.read().decode("utf-8"))     # parse JSON list of file/directory entries
        suite_files = []                                          # hold this suite's HDF5 entries before sorting and capping
        for entry in entries:                                     # filter out subdirectories and non-HDF5 repo files
            rel_path = str(entry.get("path", ""))                 # POSIX path relative to repo root
            if entry.get("type") == "file" and rel_path.endswith(".hdf5"):  # keep only LIBERO demonstration HDF5 files
                lfs = entry.get("lfs") or {}                      # Git-LFS dict holds the true payload size (not pointer size)
                size = int(lfs.get("size", entry.get("size", 0)))  # prefer LFS byte size when present; fall back to plain size
                suite_files.append(RemoteHDF5(suite=suite, rel_path=rel_path, size=size))  # record remote file metadata
        suite_files.sort(key=lambda r: r.rel_path)                # deterministic lexicographical order for reproducible --max-tasks
        if max_tasks is not None:                                 # optionally cap tasks per suite for quick smoke tests
            suite_files = suite_files[:max_tasks]                 # retain only the first max_tasks sorted files
        files.extend(suite_files)                                 # append this suite's plan to the combined list
    return files


def download_libero(
    suites: Sequence[str],
    out_dir: str | Path,
    *,
    repo_id: str = DEFAULT_HF_REPO,
    base_url: str = DEFAULT_HF_BASE,
    max_tasks: int | None = None,
    dry_run: bool = False,
) -> list[Path]:
    """Download the requested LIBERO HDF5 suites into ``out_dir`` (resumable, skips complete files)."""
    # Resolve suite aliases, query HuggingFace for file metadata, and log total transfer size.
    resolved_suites = expand_suite_names(suites)                  # expand "all"/"target" aliases and deduplicate
    root = Path(out_dir)                                          # destination root directory (local disk or external SSD)
    with stage(f"[download] listing {resolved_suites} from {repo_id}"):  # time the HuggingFace tree API lookup
        remote = list_remote_hdf5s(resolved_suites, repo_id=repo_id, base_url=base_url, max_tasks=max_tasks)  # remote file manifest
    total_gb = sum(f.size for f in remote) / 1e9                  # decimal GB across all matched HDF5 files
    log(f"[download] {len(remote)} HDF5 files across {resolved_suites} ({total_gb:.2f} GB total) -> {root}")

    # In dry-run mode, report local presence vs. missing status without transferring any data.
    if dry_run:                                                   # preview sizes and local coverage only
        for item in remote:                                       # check every remote task file against local disk
            dest = root / Path(*item.rel_path.split("/"))         # convert POSIX rel_path to OS-native path under root
            status = "present" if (dest.is_file() and (item.size <= 0 or dest.stat().st_size == item.size)) else "missing"  # exact size match
            log(f"  [{status:7s}] {item.rel_path} ({item.size / 1e6:6.1f} MB)")  # display per-file status and size in MB
        return [root / Path(*item.rel_path.split("/")) for item in remote]  # return planned local destination paths

    # Size the Progress bar to remaining bytes only so skipped/resumed bytes never fake MB/s.
    file_plan = [(item, root / Path(*item.rel_path.split("/"))) for item in remote]  # pair each remote descriptor with local path
    remaining_bytes = sum(_remaining_file_bytes(dest, item.size)[1] for item, dest in file_plan)  # un-downloaded bytes only
    scale, unit = (1_000_000, "MB") if remaining_bytes >= 1_000_000 else (1, "B")  # MB for real suites; B for small test fixtures
    total_units = max(int(round(remaining_bytes / scale)), 1)     # floor at 1 so Progress never divides by zero when all skipped
    bar = Progress("[download]", total=total_units, unit=unit)    # aggregate progress bar across all remaining bytes

    # Download each HDF5 file sequentially with HTTP Range resume and aggregate byte tracking.
    base = base_url.rstrip("/")                                   # strip trailing slash before forming /resolve/main/ URLs
    paths: list[Path] = []                                        # local HDF5 paths returned to caller
    downloaded, skipped = 0, 0                                    # counters for the final summary line
    completed_new_bytes = 0                                       # net newly downloaded bytes from finished files (excludes resumed prefixes)
    for idx, (item, dest) in enumerate(file_plan, start=1):       # 1-indexed counter for progress display
        started_at: list[int | None] = [None]                     # mutable 1-element box capturing initial resume offset on first callback
        url = f"{base}/datasets/{repo_id}/resolve/main/{quote(item.rel_path)}"  # HuggingFace direct LFS download URL

        def _on_progress(written: int, total: int, _idx: int = idx, _item: RemoteHDF5 = item,
                         _dest: Path = dest, _started: list[int | None] = started_at,
                         _base_bytes: int = completed_new_bytes) -> None:
            if _started[0] is None:                               # first callback reports the existing .part resume offset (or 0)
                _started[0] = written                             # anchor baseline so only newly fetched bytes advance ETA speed
            file_new = max(written - _started[0], 0)              # net new bytes transferred for this file during this run
            done_units = min(int((_base_bytes + file_new) // scale), bar.total)  # aggregate units clamped at bar.total
            bar.update(done_units, f"{_idx}/{len(remote)} {_item.suite}/{_dest.name} ({fmt_bytes_pair(written, total)})")  # refresh status line

        result = download_file(url, dest, expected_size=item.size, on_progress=_on_progress)  # resumable fetch + atomic rename
        if result == "downloaded":                                # file was newly downloaded or resumed to completion
            downloaded += 1                                       # increment downloaded counter
            completed_new_bytes += max(dest.stat().st_size - (started_at[0] or 0), 0)  # fold net new bytes into aggregate base
        else:
            skipped += 1                                          # already complete on disk; no network bytes transferred
        paths.append(dest)                                        # collect local path regardless of download vs. skip
    bar.finish(f"{downloaded} downloaded, {skipped} skipped")     # print final elapsed time and file counts
    return paths


def run_cli(argv: Sequence[str] | None = None) -> None:
    """CLI handler for ``python -m keeper.download --dataset libero ...``."""
    # Define LIBERO-specific CLI flags and parse the arguments forwarded by keeper.download.
    parser = argparse.ArgumentParser(prog="keeper.download --dataset libero",
                                     description="Download standard LIBERO HDF5 suites from HuggingFace.")  # plugin sub-parser
    parser.add_argument("--suites", nargs="+", default=["libero_spatial"],
                        choices=LIBERO_SUITES + ("target", "all"),
                        help="LIBERO suite(s) to download ('target' = spatial+object+goal+10, 'all' = all 5 suites).")  # suite selector
    parser.add_argument("--out", default=None,
                        help=f"Destination root directory (defaults to ${ENV_DATA_ROOT} or data/libero).")  # output folder override
    parser.add_argument("--repo-id", default=DEFAULT_HF_REPO, help="HuggingFace dataset repo ID.")  # HF repo override
    parser.add_argument("--max-tasks", type=int, default=None, help="Download at most N tasks per suite (for quick smoke tests).")  # task cap
    parser.add_argument("--dry-run", action="store_true", help="List files and sizes without downloading.")  # preview-only flag
    args = parser.parse_args(argv)                                # parse forwarded CLI args (or sys.argv if None)

    # Validate bounds, resolve the portable data root, and run the resumable download.
    if args.max_tasks is not None and args.max_tasks < 1:         # reject non-positive task limits loudly
        raise SystemExit(f"--max-tasks must be >= 1; got {args.max_tasks}")
    out_dir = resolve_data_path(args.out, ENV_DATA_ROOT, "data/libero")  # CLI flag -> env var -> repo-relative fallback
    download_libero(args.suites, out_dir, repo_id=args.repo_id, max_tasks=args.max_tasks, dry_run=args.dry_run)  # execute download
