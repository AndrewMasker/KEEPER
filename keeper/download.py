"""Resumable CLI downloader for standard LIBERO HDF5 suites from HuggingFace.

Downloads raw LIBERO ``.hdf5`` demonstration files directly to a local folder
or external SSD (``--out /path/to/ssd/libero`` or ``KEEPER_DATA_ROOT``) with
zero PyTorch, simulator, or SmolVLM dependencies.

Each file downloads into ``<dest>.part`` with HTTP ``Range`` resume and is
atomically renamed to ``<dest>`` once its byte count matches the remote file,
so an interrupted download or unplugged SSD never leaves a corrupt HDF5 file.

Examples::

    # Preview sizes without downloading:
    uv run python -m keeper.download --suites all --dry-run

    # Download just 2 tasks of libero_spatial as a fast smoke test:
    uv run python -m keeper.download --suites libero_spatial --max-tasks 2 --out /mnt/ssd/libero

    # Download all 4 target suites (33.8 GB) or everything including libero_90 (100.4 GB):
    uv run python -m keeper.download --suites target --out /mnt/ssd/libero
    uv run python -m keeper.download --suites all --out /mnt/ssd/libero
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

from keeper.data.config import (
    ENV_DATA_ROOT,
    LIBERO_SUITES,
    TARGET_SUITES,
    resolve_data_path,
)
from keeper.progress import Progress, log, stage

DEFAULT_HF_REPO = "yifengzhu-hf/LIBERO-datasets"                 # official LIBERO author's HuggingFace HDF5 mirror
DEFAULT_HF_BASE = "https://huggingface.co"                       # overridden by tests with a local HTTP server
CHUNK_BYTES = 1024 * 1024                                        # 1 MiB streaming buffer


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


def _request(url: str, *, extra_headers: dict[str, str] | None = None) -> Request:
    """Build a urllib ``Request`` attaching ``HF_TOKEN`` if present in the environment."""
    headers = {"User-Agent": "keeper-downloader/0.1"}
    token = os.environ.get("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if extra_headers:
        headers.update(extra_headers)
    return Request(url, headers=headers)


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
                # Prefer LFS size when present; fall back to top-level size.
                lfs = entry.get("lfs") or {}
                size = int(lfs.get("size", entry.get("size", 0)))
                suite_files.append(RemoteHDF5(suite=suite, rel_path=rel_path, size=size))
        suite_files.sort(key=lambda r: r.rel_path)
        if max_tasks is not None:
            suite_files = suite_files[:max_tasks]
        files.extend(suite_files)
    return files


def _fmt_bytes_pair(written: int, total: int) -> str:
    """Format ``(written, total)`` bytes cleanly as MB for real HDF5s or B for tiny test files."""
    if max(written, total) >= 1_000_000:
        return f"{written / 1e6:.1f}/{total / 1e6:.1f} MB" if total > 0 else f"{written / 1e6:.1f} MB"
    return f"{written}/{total} B" if total > 0 else f"{written} B"


def _remaining_file_bytes(dest: Path, expected_size: int) -> tuple[int, int]:
    """Return ``(existing_part_bytes, remaining_bytes)`` for ``dest`` before starting a download."""
    if dest.is_file() and (expected_size <= 0 or dest.stat().st_size == expected_size):
        return 0, 0
    part = dest.with_name(dest.name + ".part")
    existing = part.stat().st_size if part.is_file() else 0
    if expected_size > 0 and existing > expected_size:
        existing = 0                                              # stale oversized .part will be restarted
    return existing, max(expected_size - existing, 0)


def download_file(
    url: str,
    dest: Path,
    *,
    expected_size: int = 0,
    timeout: float = 60.0,
    on_progress: Callable[[int, int], None] | None = None,
) -> str:
    """Download ``url`` into ``dest`` with HTTP Range resume and atomic rename.

    Returns ``"skipped"`` if ``dest`` already exists with ``expected_size``
    bytes, or ``"downloaded"`` after writing and atomically renaming ``.part``.
    When ``on_progress`` is supplied, calls ``on_progress(written_bytes, total_bytes)``
    at transfer start and after every streamed chunk.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and (expected_size <= 0 or dest.stat().st_size == expected_size):
        return "skipped"

    part = dest.with_name(dest.name + ".part")                    # never expose a half-written .hdf5 file
    existing = part.stat().st_size if part.is_file() else 0
    if expected_size > 0 and existing > expected_size:            # stale oversized .part -> restart cleanly
        part.unlink()
        existing = 0

    headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
    try:
        resp = urlopen(_request(url, extra_headers=headers), timeout=timeout)
    except HTTPError as e:
        if e.code == 416 and existing > 0 and expected_size > 0 and existing == expected_size:
            part.replace(dest)                                    # .part was already complete
            if on_progress is not None:
                on_progress(existing, expected_size)
            return "downloaded"
        raise

    with resp:
        status = getattr(resp, "status", 200)
        # Only append if the server honored the Range request with 206 Partial Content.
        mode = "ab" if (existing > 0 and status == 206) else "wb"
        written = existing if mode == "ab" else 0
        total = expected_size
        if total <= 0:
            cl = resp.headers.get("Content-Length") if hasattr(resp, "headers") else None
            if cl and cl.isdigit():
                total = int(cl) + (existing if mode == "ab" else 0)
        if on_progress is not None:
            on_progress(written, total)                           # show initial status before first chunk arrives
        with open(part, mode) as out:
            while True:
                chunk = resp.read(CHUNK_BYTES)
                if not chunk:
                    break
                out.write(chunk)
                written += len(chunk)
                if on_progress is not None:
                    on_progress(written, total)

    if expected_size > 0 and written != expected_size:
        raise RuntimeError(f"incomplete download for {dest.name}: got {written:,} bytes, expected {expected_size:,}")
    part.replace(dest)                                            # atomic commit on local disk or external SSD
    return "downloaded"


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
            bar.update(done_units, f"{_idx}/{len(remote)} {_item.suite}/{_dest.name} ({_fmt_bytes_pair(written, total)})")

        result = download_file(url, dest, expected_size=item.size, on_progress=_on_progress)
        if result == "downloaded":
            downloaded += 1
            completed_new_bytes += max(dest.stat().st_size - (started_at[0] or 0), 0)
        else:
            skipped += 1
        paths.append(dest)
    bar.finish(f"{downloaded} downloaded, {skipped} skipped")
    return paths


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for ``python -m keeper.download``."""
    parser = argparse.ArgumentParser(description="Download standard LIBERO HDF5 suites from HuggingFace.")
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


if __name__ == "__main__":  # run as `uv run python -m keeper.download --suites libero_spatial`
    main()
