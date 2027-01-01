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

    suite: str
    rel_path: str                                                # POSIX relative path "<suite>/<filename>.hdf5"
    size: int                                                    # remote file size in bytes (0 if unknown)


def expand_suite_names(names: Sequence[str]) -> list[str]:
    """Expand suite names and aliases (``"all"``, ``"target"``) into a deduplicated ordered list."""
    out: list[str] = []
    for name in names:
        if name == "all":
            items = LIBERO_SUITES
        elif name == "target":
            items = TARGET_SUITES
        elif name in LIBERO_SUITES:
            items = (name,)
        else:
            raise ValueError(f"unknown suite {name!r}; expected one of {LIBERO_SUITES + ('target', 'all')}")
        for s in items:
            if s not in out:
                out.append(s)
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
    base = base_url.rstrip("/")
    files: list[RemoteHDF5] = []
    for suite in suites:
        api_url = f"{base}/api/datasets/{repo_id}/tree/main/{quote(suite)}"
        with urlopen(_request(api_url), timeout=timeout) as resp:
            entries = json.loads(resp.read().decode("utf-8"))
        suite_files = []
        for entry in entries:
            rel_path = str(entry.get("path", ""))
            if entry.get("type") == "file" and rel_path.endswith(".hdf5"):
                lfs = entry.get("lfs") or {}                     # prefer LFS size when present
                size = int(lfs.get("size", entry.get("size", 0)))
                suite_files.append(RemoteHDF5(suite=suite, rel_path=rel_path, size=size))
        suite_files.sort(key=lambda r: r.rel_path)
        if max_tasks is not None:
            suite_files = suite_files[:max_tasks]
        files.extend(suite_files)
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
    resolved_suites = expand_suite_names(suites)
    root = Path(out_dir)
    with stage(f"[download] listing {resolved_suites} from {repo_id}"):
        remote = list_remote_hdf5s(resolved_suites, repo_id=repo_id, base_url=base_url, max_tasks=max_tasks)
    total_gb = sum(f.size for f in remote) / 1e9
    log(f"[download] {len(remote)} HDF5 files across {resolved_suites} ({total_gb:.2f} GB total) -> {root}")

    if dry_run:
        for item in remote:
            dest = root / Path(*item.rel_path.split("/"))
            status = "present" if (dest.is_file() and (item.size <= 0 or dest.stat().st_size == item.size)) else "missing"
            log(f"  [{status:7s}] {item.rel_path} ({item.size / 1e6:6.1f} MB)")
        return [root / Path(*item.rel_path.split("/")) for item in remote]

    # Size the Progress bar to remaining bytes only so skipped/resumed bytes never fake MB/s.
    file_plan = [(item, root / Path(*item.rel_path.split("/"))) for item in remote]
    remaining_bytes = sum(_remaining_file_bytes(dest, item.size)[1] for item, dest in file_plan)
    scale, unit = (1_000_000, "MB") if remaining_bytes >= 1_000_000 else (1, "B")
    total_units = max(int(round(remaining_bytes / scale)), 1)
    bar = Progress("[download]", total=total_units, unit=unit)

    base = base_url.rstrip("/")
    paths: list[Path] = []
    downloaded, skipped = 0, 0
    completed_new_bytes = 0
    for idx, (item, dest) in enumerate(file_plan, start=1):
        started_at: list[int | None] = [None]
        url = f"{base}/datasets/{repo_id}/resolve/main/{quote(item.rel_path)}"

        def _on_progress(written: int, total: int, _idx: int = idx, _item: RemoteHDF5 = item,
                         _dest: Path = dest, _started: list[int | None] = started_at,
                         _base_bytes: int = completed_new_bytes) -> None:
            if _started[0] is None:
                _started[0] = written
            file_new = max(written - _started[0], 0)
            done_units = min(int((_base_bytes + file_new) // scale), bar.total)
            bar.update(done_units, f"{_idx}/{len(remote)} {_item.suite}/{_dest.name} ({fmt_bytes_pair(written, total)})")

        result = download_file(url, dest, expected_size=item.size, on_progress=_on_progress)
        if result == "downloaded":
            downloaded += 1
            completed_new_bytes += max(dest.stat().st_size - (started_at[0] or 0), 0)
        else:
            skipped += 1
        paths.append(dest)
    bar.finish(f"{downloaded} downloaded, {skipped} skipped")
    return paths


def run_cli(argv: Sequence[str] | None = None) -> None:
    """CLI handler for ``python -m keeper.download --dataset libero ...``."""
    parser = argparse.ArgumentParser(prog="keeper.download --dataset libero",
                                     description="Download standard LIBERO HDF5 suites from HuggingFace.")
    parser.add_argument("--suites", nargs="+", default=["libero_spatial"],
                        choices=LIBERO_SUITES + ("target", "all"),
                        help="LIBERO suite(s) to download ('target' = spatial+object+goal+10, 'all' = all 5 suites).")
    parser.add_argument("--out", default=None,
                        help=f"Destination root directory (defaults to ${ENV_DATA_ROOT} or data/libero).")
    parser.add_argument("--repo-id", default=DEFAULT_HF_REPO, help="HuggingFace dataset repo ID.")
    parser.add_argument("--max-tasks", type=int, default=None, help="Download at most N tasks per suite (for quick smoke tests).")
    parser.add_argument("--dry-run", action="store_true", help="List files and sizes without downloading.")
    args = parser.parse_args(argv)

    if args.max_tasks is not None and args.max_tasks < 1:
        raise SystemExit(f"--max-tasks must be >= 1; got {args.max_tasks}")
    out_dir = resolve_data_path(args.out, ENV_DATA_ROOT, "data/libero")
    download_libero(args.suites, out_dir, repo_id=args.repo_id, max_tasks=args.max_tasks, dry_run=args.dry_run)
